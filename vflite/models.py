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
    ConditionalConformerBlock,
    StreamingLSTMStack,
    SwappableSpeakerAdapter,
)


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
    layers_cache: Dict[str, Any] = {}
    for i in range(cfg.model.num_layers):
        layers_cache[f"block_{i}"] = {
            "attn": {
                "k": jnp.zeros((batch_size, w, cfg.model.num_heads, head_dim), dtype=dtype),
                "v": jnp.zeros((batch_size, w, cfg.model.num_heads, head_dim), dtype=dtype),
                "valid_len": jnp.zeros((batch_size,), dtype=jnp.int32),
            },
            "conv": jnp.zeros((batch_size, pad_len, d_model), dtype=dtype),
        }
    return layers_cache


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

        # 1. Flatten acoustic input to (B, T, F_in)
        if mcfg.output_mode == "waveform_crm":
            bsz, t_len, freq_bins, _ = noisy_features.shape
            x_in = noisy_features.reshape(bsz, t_len, freq_bins * 2)
        else:
            bsz, t_len, freq_bins = noisy_features.shape
            x_in = noisy_features

        # V2 Joint AEC branch: fuse mic signal + far-end reference + elementwise match
        if mcfg.enable_aec:
            if ref_features is None:
                ref_flat = jnp.zeros_like(x_in)
            elif mcfg.output_mode == "waveform_crm":
                ref_flat = ref_features.reshape(bsz, t_len, freq_bins * 2)
            else:
                ref_flat = ref_features
            x_in = jnp.concatenate([x_in, ref_flat, x_in * ref_flat], axis=-1)

        # Frame-wise input stem (strictly frame-wise -> streaming exact)
        h = nn.Dense(mcfg.d_model, name="input_proj")(x_in)
        h = nn.LayerNorm(name="input_ln")(h)
        h = nn.silu(h)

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

        # 3. Layer-0 enrolled speaker summary (undiluted for K=1) + per-layer contextual
        # multi-user attentive speaker selection inside blocks 1..L-1 (strictly frame-wise
        # on contextualized hidden states -> zero extra streaming cache, bit-exact streaming!).
        if scfg.multi_user:
            if speaker_mask is None:
                m_f = jnp.ones((bsz, spk_proj.shape[1], 1), dtype=h.dtype)
            else:
                m_f = (speaker_mask > 0.5).astype(h.dtype)[:, :, None]
            e_mean = jnp.sum(spk_proj * m_f, axis=1, keepdims=True) / jnp.maximum(
                jnp.sum(m_f, axis=1, keepdims=True), 1.0
            )
            e_mean = e_mean / jnp.sqrt(
                jnp.sum(jnp.square(e_mean), axis=-1, keepdims=True) + 1e-12
            )
            cond_init = jnp.broadcast_to(e_mean, (bsz, t_len, cond_dim))
        else:
            cond_init = jnp.broadcast_to(spk_proj[:, :1, :], (bsz, t_len, cond_dim))

        # 4. Backbone (Conditional Conformer OR Streaming LSTM)
        next_cache: Optional[Dict[str, Any]]
        speaker_weights: Optional[jnp.ndarray] = None
        speaker_attn_logits: Optional[jnp.ndarray] = None
        if mcfg.backbone == "lstm":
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
        elif mcfg.backbone == "cond_conformer":
            next_blocks: Dict[str, Any] = {}
            all_logits = []
            for idx in range(mcfg.num_layers):
                block_cache = None if cache is None else cache.get(f"block_{idx}")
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
            next_cache = next_blocks if mcfg.causal else None
            if all_logits:
                speaker_attn_logits = jnp.mean(jnp.stack(all_logits, axis=0), axis=0)
        else:
            raise ValueError(f"Unsupported backbone={mcfg.backbone!r}")

        if speaker_weights is None:
            k_out = spk_proj.shape[1] + 1 if scfg.multi_user else 1
            speaker_weights = jnp.full(
                (bsz, t_len, k_out), 1.0 / float(k_out), dtype=h.dtype
            )

        # 5. Adaptive suppression noise-type head (optional)
        outputs: Dict[str, jnp.ndarray] = {"speaker_weights": speaker_weights}
        if speaker_attn_logits is not None:
            outputs["speaker_attn_logits"] = speaker_attn_logits
        if mcfg.adaptive_suppression:
            noise_logits = nn.Dense(1, name="noise_type_head")(h)
            outputs["noise_type_logits"] = noise_logits

        # 6. Output head
        if mcfg.output_mode == "waveform_crm":
            raw = nn.Dense(freq_bins * 2, name="mask_head")(h)
            raw_ri = raw.reshape(bsz, t_len, freq_bins, 2)
            # Center initial real-mask logit near identity `(1 + 0j)` for clean startup.
            id_bias = math.atanh(min(1.0 / max(float(mcfg.crm_bound), 1.05), 0.95))
            raw_ri = raw_ri + jnp.asarray([id_bias, 0.0], dtype=raw_ri.dtype)
            mask = mcfg.crm_bound * jnp.tanh(raw_ri)
            enhanced = _apply_complex_mask(
                noisy_features, mask, suppression_strength=suppression_strength
            )
        elif mcfg.output_mode == "stft_mag":
            raw = nn.Dense(freq_bins, name="mask_head")(h)
            mask = jax.nn.sigmoid(raw)
            alpha = jnp.asarray(suppression_strength, dtype=noisy_features.dtype)
            eff_mask = (1.0 - alpha) + alpha * mask
            enhanced = noisy_features * eff_mask
        elif mcfg.output_mode in ("mel128", "mel80"):
            out_bins = 128 if mcfg.output_mode == "mel128" else 80
            # VoiceFilter-Lite feature-domain mask/residual enhancement
            mask = jax.nn.sigmoid(nn.Dense(out_bins, name="mask_head")(h))
            residual = nn.Dense(out_bins, name="residual_head")(h)
            alpha = jnp.asarray(suppression_strength, dtype=noisy_features.dtype)
            # In log-Mel space, attenuation shifts downward; residual refines clean speech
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
