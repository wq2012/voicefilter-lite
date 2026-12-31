"""Unified VoiceFilter-Lite V1 (TSE) + V2 (Joint AEC) JAX/Flax architecture.

Supports:
  - Output modes:
      * `waveform_crm`: Complex Ratio Mask on compressed STFT `(B, T, F, 2)`
      * `stft_mag`: Universal STFT magnitude mask `(B, T, F)` -> Whisper/Qwen/NeMo/Kaldi
      * `mel128` / `mel80`: Native log-Mel ASR feature enhancement `(B, T, M)`
  - Temporal modes:
      * `causal=True`: Strict causal streaming with explicit state carry
      * `causal=False`: Offline full-context / bidirectional (for Whisper / Qwen3-ASR)
  - Backbones: `cond_conformer` (Conditional Conformer) and `lstm` (VoiceFilter-Lite)
  - Multi-user Attentive Speaker Embedding (K >= 1 + dummy embedding)
  - Scheme B Swappable Speaker Adapter (multi-encoder shared conditioning space)
  - Adaptive Suppression (noise-type head + suppression strength interpolation)
  - V2 Joint AEC branch (`enable_aec=True`, far-end reference conditioning)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

from flax import linen as nn
import jax
import jax.numpy as jnp

from vflite.configs import VFLiteConfig
from vflite.layers import (
    AttentiveSpeakerPool,
    CausalConv2d,
    ConditionalConformerBlock,
    StreamingLSTMStack,
    SwappableSpeakerAdapter,
)

# 2D TF-UNet channel pyramid (encoder downsamples along F only; stride=1 on T).
_UNET_CHANNELS = (32, 48, 64, 64, 32)
_UNET_STRIDES = (1, 2, 2, 2, 2)


def _tf_input_channels(cfg: VFLiteConfig) -> int:
    """Return input channel count for the 2D TF-UNet / frequency stem."""
    mode = cfg.model.output_mode
    base = 4 if mode == "waveform_crm" else (2 if mode == "stft_mag" else 1)
    return base * 3 if cfg.model.enable_aec else base


def _freq_dims(cfg: VFLiteConfig) -> Tuple[int, ...]:
    """Compute frequency-axis sizes across the 5-level 2D TF-UNet encoder."""
    mode = cfg.model.output_mode
    if mode in ("waveform_crm", "stft_mag"):
        f0 = int(cfg.audio.freq_bins)
    elif mode == "mel128":
        f0 = 128
    else:
        f0 = 80
    dims = [f0]
    f = f0
    for sf in _UNET_STRIDES:
        f = (f + sf - 1) // sf
        dims.append(f)
    return tuple(dims)  # (f0, f1, f2, f3, f4, f5)


def input_feature_dim(cfg: VFLiteConfig) -> int:
    """Return per-frame acoustic input dimension before optional AEC concat."""
    if cfg.model.output_mode == "waveform_crm":
        return cfg.audio.freq_bins * 2
    if cfg.model.output_mode == "stft_mag":
        return cfg.audio.freq_bins
    if cfg.model.output_mode == "mel128":
        return 128
    if cfg.model.output_mode == "mel80":
        return 80
    raise ValueError(f"Unsupported output_mode={cfg.model.output_mode!r}")


def init_streaming_cache(
    cfg: VFLiteConfig, batch_size: int = 1, dtype: Any = jnp.float32
) -> Optional[Dict[str, Any]]:
    """Allocate explicit zero-initialized streaming cache for a causal model."""
    if not cfg.model.causal:
        return None
    d_model = cfg.model.d_model
    if cfg.model.backbone == "lstm":
        return {
            f"layer_{i}": (
                jnp.zeros((batch_size, d_model), dtype=dtype),
                jnp.zeros((batch_size, d_model), dtype=dtype),
            )
            for i in range(cfg.model.num_layers)
        }
    head_dim = d_model // cfg.model.num_heads
    pad_len = cfg.model.conv_kernel_size - 1
    w = cfg.model.max_attention_cache_frames
    f_dims = _freq_dims(cfg)
    c_in0 = _tf_input_channels(cfg)
    enc_in_ch = (c_in0,) + _UNET_CHANNELS[:-1]
    enc_cache = {
        f"e{i + 1}": jnp.zeros((batch_size, 2, f_dims[i], enc_in_ch[i]), dtype=dtype)
        for i in range(5)
    }
    blocks_cache = {
        f"block_{i}": {
            "attn": {
                "k": jnp.zeros(
                    (batch_size, w, cfg.model.num_heads, head_dim), dtype=dtype
                ),
                "v": jnp.zeros(
                    (batch_size, w, cfg.model.num_heads, head_dim), dtype=dtype
                ),
                "valid_len": jnp.zeros((batch_size,), dtype=jnp.int32),
            },
            "conv": jnp.zeros((batch_size, pad_len, d_model), dtype=dtype),
        }
        for i in range(cfg.model.num_layers)
    }
    # Decoder levels d4..d1 concat upsampled prev + skip e4..e1
    dec_specs = [
        ("d4", f_dims[4], _UNET_CHANNELS[4] + _UNET_CHANNELS[3]),
        ("d3", f_dims[3], _UNET_CHANNELS[3] + _UNET_CHANNELS[2]),
        ("d2", f_dims[2], _UNET_CHANNELS[2] + _UNET_CHANNELS[1]),
        ("d1", f_dims[1], _UNET_CHANNELS[1] + _UNET_CHANNELS[0]),
    ]
    dec_cache = {
        name: jnp.zeros((batch_size, 2, f_sz, c_sz), dtype=dtype)
        for name, f_sz, c_sz in dec_specs
    }
    return {"enc": enc_cache, "blocks": blocks_cache, "dec": dec_cache}


def _apply_complex_mask(
    noisy_ri: jnp.ndarray,
    mask_ri: jnp.ndarray,
    suppression_strength: float = 1.0,
) -> jnp.ndarray:
    """Apply complex mask `(B, T, F, 2)` to compressed STFT `(B, T, F, 2)`.

    When `suppression_strength < 1.0`, linearly interpolates the complex mask
    toward identity `(1 + 0j)` for smooth VoiceFilter-Lite adaptive suppression.
    """
    alpha = jnp.asarray(suppression_strength, dtype=noisy_ri.dtype)
    mr = (1.0 - alpha) + alpha * mask_ri[..., 0]
    mi = alpha * mask_ri[..., 1]
    yr = noisy_ri[..., 0]
    yi = noisy_ri[..., 1]
    out_r = yr * mr - yi * mi
    out_i = yr * mi + yi * mr
    return jnp.stack([out_r, out_i], axis=-1)


class VoiceFilterLite(nn.Module):
    """Unified VoiceFilter-Lite model supporting V1 TSE and V2 Joint AEC."""

    cfg: VFLiteConfig

    @nn.compact
    def __call__(
        self,
        noisy_features: jnp.ndarray,
        speaker_embs: jnp.ndarray,
        speaker_mask: Optional[jnp.ndarray] = None,
        ref_features: Optional[jnp.ndarray] = None,
        cache: Optional[Dict[str, Any]] = None,
        *,
        encoder_name: Optional[str] = None,
        suppression_strength: float = 1.0,
        deterministic: bool = True,
    ) -> Tuple[Dict[str, jnp.ndarray], Optional[Dict[str, Any]]]:
        """Run forward pass (offline full utterance OR streaming chunk).

        Args:
          noisy_features:
            - `waveform_crm`: compressed complex STFT `(B, T, F, 2)`
            - `stft_mag`: compressed STFT magnitude `(B, T, F)`
            - `mel128` / `mel80`: log-Mel spectrogram `(B, T, M)`
          speaker_embs: Enrolled speaker embedding(s) `(B, K, D_e)` or `(B, D_e)`.
          speaker_mask: Optional binary mask `(B, K)` (1 = active enrolled speaker).
          ref_features: Optional far-end AEC reference matching `noisy_features`
            shape when `cfg.model.enable_aec=True`.
          cache: Optional explicit streaming state (from `init_streaming_cache`).
          encoder_name: Name of speaker encoder adapter to use when
            `cfg.speaker.use_adapter=True` (defaults to `cfg.speaker.default_encoder`).
          suppression_strength: Adaptive suppression strength in `[0, 1]`.
          deterministic: Disable dropout when True.

        Returns:
          `(outputs_dict, next_cache)` where `outputs_dict` contains:
            - `"enhanced"`: enhanced spectrum/features matching `noisy_features` shape
            - `"mask"`: raw predicted mask / residual
            - `"speaker_weights"`: `(B, T, K+1)` attentive speaker weights
            - `"noise_type_logits"`: `(B, T, 1)` speech-interferer logit (when enabled)
        """
        mcfg = self.cfg.model
        scfg = self.cfg.speaker

        # 1. Phase-invariant time-frequency input representation (mag + log-mag +
        # complex Re/Im for waveform_crm; mag + log-mag for stft_mag).
        eps = self.cfg.audio.eps
        if mcfg.output_mode == "waveform_crm":
            bsz, t_len, freq_bins, _ = noisy_features.shape
            mag = jnp.sqrt(
                jnp.square(noisy_features[..., 0])
                + jnp.square(noisy_features[..., 1])
                + eps * eps
            )
            log_mag = jnp.log(mag + 1e-4) * 0.25
            feat_tf = jnp.concatenate(
                [mag[..., None], log_mag[..., None], noisy_features], axis=-1
            )  # (B, T, F, 4)
        elif mcfg.output_mode == "stft_mag":
            bsz, t_len, freq_bins = noisy_features.shape
            log_mag = jnp.log(jnp.maximum(noisy_features, 0.0) + 1e-4) * 0.25
            feat_tf = jnp.stack([noisy_features, log_mag], axis=-1)  # (B, T, F, 2)
        else:
            bsz, t_len, freq_bins = noisy_features.shape
            feat_tf = noisy_features[..., None]  # (B, T, M, 1)

        # V2 Joint AEC branch: fuse mic + far-end reference + cross-spectral product
        if mcfg.enable_aec:
            if ref_features is None:
                ref_tf = jnp.zeros_like(feat_tf)
            elif mcfg.output_mode == "waveform_crm":
                r_mag = jnp.sqrt(
                    jnp.square(ref_features[..., 0])
                    + jnp.square(ref_features[..., 1])
                    + eps * eps
                )
                r_log = jnp.log(r_mag + 1e-4) * 0.25
                ref_tf = jnp.concatenate(
                    [r_mag[..., None], r_log[..., None], ref_features], axis=-1
                )
            elif mcfg.output_mode == "stft_mag":
                r_log = jnp.log(jnp.maximum(ref_features, 0.0) + 1e-4) * 0.25
                ref_tf = jnp.stack([ref_features, r_log], axis=-1)
            else:
                ref_tf = ref_features[..., None]
            feat_tf = jnp.concatenate([feat_tf, ref_tf, feat_tf * ref_tf], axis=-1)

        # 2. Speaker embedding projection (Scheme B swappable adapter OR direct)
        if speaker_embs.ndim == 2:
            spk_raw = speaker_embs[:, None, :]
        else:
            spk_raw = speaker_embs

        if scfg.use_adapter:
            enc_key = encoder_name or scfg.default_encoder
            adapter_name = f"speaker_adapter_{enc_key}"
            spk_proj = SwappableSpeakerAdapter(
                adapter_dim=scfg.adapter_dim, name=adapter_name
            )(spk_raw)
            cond_dim = scfg.adapter_dim
        else:
            norm = jnp.sqrt(jnp.sum(jnp.square(spk_raw), axis=-1, keepdims=True) + 1e-12)
            spk_proj = spk_raw / norm
            cond_dim = int(spk_proj.shape[-1])

        if scfg.multi_user:
            if speaker_mask is None:
                m_f = jnp.ones((bsz, spk_proj.shape[1], 1), dtype=feat_tf.dtype)
            else:
                m_f = (speaker_mask > 0.5).astype(feat_tf.dtype)[:, :, None]
            e_mean = jnp.sum(spk_proj * m_f, axis=1, keepdims=True) / jnp.maximum(
                jnp.sum(m_f, axis=1, keepdims=True), 1.0
            )
            e_mean = e_mean / jnp.sqrt(
                jnp.sum(jnp.square(e_mean), axis=-1, keepdims=True) + 1e-12
            )
            cond_init = jnp.broadcast_to(e_mean, (bsz, t_len, cond_dim))
        else:
            cond_init = jnp.broadcast_to(spk_proj[:, :1, :], (bsz, t_len, cond_dim))

        # 3 & 4. Backbone:
        #   - `cond_conformer`: 2D Causal/Non-Causal TF-UNet + Bottleneck Conditional
        #     Conformer with per-layer contextual cosine multi-user attention & multi-scale
        #     decoder FiLM (preserves exact time-frequency harmonic/formant resolution).
        #   - `lstm`: Lightweight frame-wise frequency-conv stem + Pre-LN LSTM stack.
        next_cache: Optional[Dict[str, Any]]
        speaker_weights: Optional[jnp.ndarray] = None
        speaker_attn_logits: Optional[jnp.ndarray] = None
        d1_tf: Optional[jnp.ndarray] = None

        if mcfg.backbone == "lstm":
            c_in = feat_tf.shape[-1]
            stem = feat_tf.reshape(bsz * t_len, freq_bins, c_in)
            stem = nn.silu(
                nn.Conv(features=16, kernel_size=(5,), padding="SAME", name="freq_conv1")(stem)
            )
            stem = nn.silu(
                nn.Conv(
                    features=8, kernel_size=(5,), strides=(2,), padding="SAME", name="freq_conv2"
                )(stem)
            )
            h = nn.silu(nn.Dense(mcfg.d_model, name="input_proj")(stem.reshape(bsz, t_len, -1)))
            h_stem = h
            h, next_cache, speaker_weights, speaker_attn_logits = StreamingLSTMStack(
                d_model=mcfg.d_model,
                num_layers=mcfg.num_layers,
                causal=mcfg.causal,
                conditioning_type=mcfg.conditioning_type,
                dropout=mcfg.dropout,
                multi_user=scfg.multi_user,
                attention_heads=scfg.attention_heads,
                name="lstm_backbone",
            )(
                h,
                cond_init,
                cache,
                speaker_embs=spk_proj,
                speaker_mask=speaker_mask,
                deterministic=deterministic,
            )
            h = nn.LayerNorm(name="backbone_final_ln")(h + h_stem)
            h_global = h
        elif mcfg.backbone == "cond_conformer":
            enc_c_in = None if cache is None else cache.get("enc")
            blk_c_in = None if cache is None else cache.get("blocks")
            dec_c_in = None if cache is None else cache.get("dec")

            # 2D TF-UNet Encoder (downsamples along F only; stride=1 on T)
            enc_feats = []
            next_enc: Dict[str, Any] = {}
            cur = feat_tf
            for idx, (ch, sf) in enumerate(zip(_UNET_CHANNELS, _UNET_STRIDES), start=1):
                c_prev = None if enc_c_in is None else enc_c_in.get(f"e{idx}")
                cur, c_next = CausalConv2d(
                    features=ch, kt=3, kf=5, sf=sf, causal=mcfg.causal, name=f"enc_e{idx}"
                )(cur, c_prev)
                cur = nn.silu(cur)
                enc_feats.append(cur)
                if mcfg.causal:
                    next_enc[f"e{idx}"] = c_next

            e1, e2, e3, e4, e5 = enc_feats
            f_bot = int(e5.shape[2])
            h = nn.Dense(mcfg.d_model, name="input_proj")(
                e5.reshape((bsz, t_len, f_bot * _UNET_CHANNELS[4]))
            )

            # Bottleneck Conditional Conformer with contextual multi-user attention
            next_blocks: Dict[str, Any] = {}
            all_logits = []
            cond_l = cond_init
            for idx in range(mcfg.num_layers):
                block_cache = None if blk_c_in is None else blk_c_in.get(f"block_{idx}")
                if idx == 0:
                    cond_l = cond_init
                else:
                    cond_l, spk_w, spk_logits = AttentiveSpeakerPool(
                        embed_dim=cond_dim,
                        num_heads=scfg.attention_heads,
                        multi_user=scfg.multi_user,
                        name=f"speaker_pool_{idx}",
                    )(h, spk_proj, speaker_mask)
                    speaker_weights = spk_w
                    all_logits.append(spk_logits)
                h, next_block_cache = ConditionalConformerBlock(
                    d_model=mcfg.d_model,
                    num_heads=mcfg.num_heads,
                    conv_kernel_size=mcfg.conv_kernel_size,
                    ffn_expansion=mcfg.ffn_expansion,
                    causal=mcfg.causal,
                    max_cache_frames=mcfg.max_attention_cache_frames,
                    conditioning_type=mcfg.conditioning_type,
                    dropout=mcfg.dropout,
                    name=f"conformer_{idx}",
                )(h, cond_l, block_cache, deterministic=deterministic)
                if mcfg.causal:
                    next_blocks[f"block_{idx}"] = next_block_cache

            h_global = nn.LayerNorm(name="backbone_final_ln")(h)
            if all_logits:
                speaker_attn_logits = jnp.mean(jnp.stack(all_logits, axis=0), axis=0)

            # 2D TF-UNet Decoder with full-resolution skips & multi-scale speaker FiLM
            d_cur = nn.silu(
                nn.Dense(f_bot * _UNET_CHANNELS[4], name="bot_out")(h_global)
            ).reshape(bsz, t_len, f_bot, _UNET_CHANNELS[4])

            next_dec: Dict[str, Any] = {}
            dec_stages = [
                ("d4", e4, _UNET_CHANNELS[3]),
                ("d3", e3, _UNET_CHANNELS[2]),
                ("d2", e2, _UNET_CHANNELS[1]),
                ("d1", e1, _UNET_CHANNELS[0]),
            ]
            for d_name, skip, out_ch in dec_stages:
                x_up = jnp.repeat(d_cur, 2, axis=2)[:, :, : int(skip.shape[2]), :]
                cat = jnp.concatenate([x_up, skip], axis=-1)
                c_prev = None if dec_c_in is None else dec_c_in.get(d_name)
                y, c_next = CausalConv2d(
                    features=out_ch, kt=3, kf=5, sf=1, causal=mcfg.causal, name=f"dec_{d_name}"
                )(cat, c_prev)
                if mcfg.causal:
                    next_dec[d_name] = c_next
                c_norm = nn.LayerNorm(name=f"dec_{d_name}_cln")(cond_l)
                gb = nn.Dense(
                    2 * out_ch,
                    kernel_init=nn.initializers.normal(stddev=0.02),
                    name=f"dec_{d_name}_film",
                )(c_norm)[:, :, None, :]
                gamma, beta = jnp.split(gb, 2, axis=-1)
                d_cur = nn.silu(y * (1.0 + jnp.tanh(gamma)) + 0.5 * jnp.tanh(beta))

            d1_tf = d_cur  # (B, T, F, 32)
            next_cache = (
                {"enc": next_enc, "blocks": next_blocks, "dec": next_dec}
                if mcfg.causal
                else None
            )
        else:
            raise ValueError(f"Unsupported backbone={mcfg.backbone!r}")

        if speaker_weights is None:
            k_out = spk_proj.shape[1] + 1 if scfg.multi_user else 1
            speaker_weights = jnp.full(
                (bsz, t_len, k_out), 1.0 / float(k_out), dtype=h_global.dtype
            )

        # 5. Adaptive suppression noise-type head (optional)
        outputs: Dict[str, jnp.ndarray] = {"speaker_weights": speaker_weights}
        if speaker_attn_logits is not None:
            outputs["speaker_attn_logits"] = speaker_attn_logits
        if mcfg.adaptive_suppression:
            noise_logits = nn.Dense(1, name="noise_type_head")(h_global)
            outputs["noise_type_logits"] = noise_logits

        # 6. Output head
        small_head_init = nn.initializers.normal(stddev=0.02)
        if d1_tf is not None:
            if mcfg.output_mode == "waveform_crm":
                raw_ri = nn.Conv(
                    features=2,
                    kernel_size=(1, 1),
                    kernel_init=small_head_init,
                    bias_init=nn.initializers.zeros,
                    name="mask_head",
                )(d1_tf)
                id_bias = math.atanh(min(1.0 / max(float(mcfg.crm_bound), 1.05), 0.95))
                raw_ri = raw_ri + jnp.asarray([id_bias, 0.0], dtype=raw_ri.dtype)
                mask = mcfg.crm_bound * jnp.tanh(raw_ri)
                enhanced = _apply_complex_mask(
                    noisy_features, mask, suppression_strength=suppression_strength
                )
            elif mcfg.output_mode == "stft_mag":
                raw = nn.Conv(
                    features=1,
                    kernel_size=(1, 1),
                    kernel_init=small_head_init,
                    bias_init=nn.initializers.zeros,
                    name="mask_head",
                )(d1_tf)[..., 0]
                mask = jax.nn.sigmoid(raw)
                alpha = jnp.asarray(suppression_strength, dtype=noisy_features.dtype)
                eff_mask = (1.0 - alpha) + alpha * mask
                enhanced = noisy_features * eff_mask
            elif mcfg.output_mode in ("mel128", "mel80"):
                mask = jax.nn.sigmoid(
                    nn.Conv(
                        features=1,
                        kernel_size=(1, 1),
                        kernel_init=small_head_init,
                        bias_init=nn.initializers.zeros,
                        name="mask_head",
                    )(d1_tf)[..., 0]
                )
                residual = nn.Conv(
                    features=1,
                    kernel_size=(1, 1),
                    kernel_init=small_head_init,
                    bias_init=nn.initializers.zeros,
                    name="residual_head",
                )(d1_tf)[..., 0]
                alpha = jnp.asarray(suppression_strength, dtype=noisy_features.dtype)
                delta = residual - (1.0 - mask) * 2.0
                enhanced = noisy_features + alpha * delta
            else:
                raise ValueError(f"Unsupported output_mode={mcfg.output_mode!r}")
        else:
            h_head = nn.silu(nn.Dense(mcfg.d_model, name="head_proj")(h_global))
            if mcfg.output_mode == "waveform_crm":
                raw = nn.Dense(
                    freq_bins * 2,
                    kernel_init=small_head_init,
                    bias_init=nn.initializers.zeros,
                    name="mask_head",
                )(h_head)
                raw_ri = raw.reshape(bsz, t_len, freq_bins, 2)
                id_bias = math.atanh(min(1.0 / max(float(mcfg.crm_bound), 1.05), 0.95))
                raw_ri = raw_ri + jnp.asarray([id_bias, 0.0], dtype=raw_ri.dtype)
                mask = mcfg.crm_bound * jnp.tanh(raw_ri)
                enhanced = _apply_complex_mask(
                    noisy_features, mask, suppression_strength=suppression_strength
                )
            elif mcfg.output_mode == "stft_mag":
                raw = nn.Dense(
                    freq_bins,
                    kernel_init=small_head_init,
                    bias_init=nn.initializers.zeros,
                    name="mask_head",
                )(h_head)
                mask = jax.nn.sigmoid(raw)
                alpha = jnp.asarray(suppression_strength, dtype=noisy_features.dtype)
                eff_mask = (1.0 - alpha) + alpha * mask
                enhanced = noisy_features * eff_mask
            elif mcfg.output_mode in ("mel128", "mel80"):
                out_bins = 128 if mcfg.output_mode == "mel128" else 80
                mask = jax.nn.sigmoid(
                    nn.Dense(
                        out_bins,
                        kernel_init=small_head_init,
                        bias_init=nn.initializers.zeros,
                        name="mask_head",
                    )(h_head)
                )
                residual = nn.Dense(
                    out_bins,
                    kernel_init=small_head_init,
                    bias_init=nn.initializers.zeros,
                    name="residual_head",
                )(h_head)
                alpha = jnp.asarray(suppression_strength, dtype=noisy_features.dtype)
                delta = residual - (1.0 - mask) * 2.0
                enhanced = noisy_features + alpha * delta
            else:
                raise ValueError(f"Unsupported output_mode={mcfg.output_mode!r}")

        outputs["mask"] = mask
        outputs["enhanced"] = enhanced
        return outputs, next_cache


def count_parameters(params: Any) -> int:
    """Count total scalar parameters in a Flax parameter pytree."""
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))
