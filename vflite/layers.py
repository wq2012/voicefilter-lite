"""Streaming-exact JAX/Flax building blocks for VoiceFilter-Lite V1 & V2.

Every causal module uses explicit functional state tuples `(out, next_state)`
so that:
  1. Offline full-sequence execution and arbitrary chunk-by-chunk streaming
     execution are mathematically identical (< 1e-5 float32 tolerance).
  2. Export to stateful ONNX and TFLite graphs maps 1-to-1 with fixed-size
     state tensors (no unbounded KV caches, no global step overflow on 24h streams).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

from flax import linen as nn
import jax
import jax.numpy as jnp


def _alibi_slopes(num_heads: int) -> jnp.ndarray:
    """Standard ALiBi geometric head slopes (Press et al., 2022)."""
    closest_pow2 = 2 ** math.floor(math.log2(max(num_heads, 1)))
    base = 2.0 ** (-(2.0 ** -(math.log2(closest_pow2) - 3.0)))
    slopes = [base ** (i + 1) for i in range(closest_pow2)]
    if closest_pow2 < num_heads:
        extra_base = 2.0 ** (-(2.0 ** -(math.log2(2 * closest_pow2) - 3.0)))
        extra = [extra_base ** (2 * i + 1) for i in range(num_heads - closest_pow2)]
        slopes.extend(extra)
    return jnp.asarray(slopes[:num_heads], dtype=jnp.float32)


class SwappableSpeakerAdapter(nn.Module):
    """Scheme B: Lightweight swappable speaker adapter into a shared space.

    Maps a speaker encoder's raw embedding space (e.g. FlaxSpeaker 256-D,
    WeSpeaker ResNet34 256-D, WeSpeaker CAM++ 192/512-D) into a shared
    L2-normalized conditioning space `adapter_dim`. When fine-tuning for a new
    speaker encoder, only this small adapter needs to be trained.
    """

    adapter_dim: int = 128

    @nn.compact
    def __call__(self, emb: jnp.ndarray) -> jnp.ndarray:
        """Project `(..., D_in)` speaker embeddings to `(..., adapter_dim)`."""
        # Safe L2-normalization (eps inside sqrt prevents NaN grad on zero-padded slots).
        norm = jnp.sqrt(jnp.sum(jnp.square(emb), axis=-1, keepdims=True) + 1e-12)
        x = emb / norm
        h = nn.Dense(self.adapter_dim, name="proj_in")(x)
        h = nn.LayerNorm(name="ln")(h)
        h = nn.silu(h)
        out = nn.Dense(self.adapter_dim, name="proj_out")(h)
        out_norm = jnp.sqrt(jnp.sum(jnp.square(out), axis=-1, keepdims=True) + 1e-12)
        return out / out_norm


class AttentiveSpeakerPool(nn.Module):
    """Multi-user Attentive Speaker Embedding with learnable dummy fallback.

    Implements the multi-user mechanism from ASRU 2021 (`arXiv:2107.01201`) and
    Odyssey 2022 (`arXiv:2202.12169`):
      - Accepts `K >= 1` enrolled speaker embeddings `(B, K, D_e)` and a binary
        mask `(B, K)` indicating active enrolled slots.
      - Prepends a learnable dummy embedding `e_0` representing non-enrolled
        speakers or silence frames.
      - At every frame `t`, attends over `[e_0, e_1, ..., e_K]` using the
        acoustic feature `h_t` as query -> frame-level speaker vector `(B, T, D_e)`.
      - Strictly frame-wise (zero temporal dependency -> bit-exact streaming!).
    """

    embed_dim: int
    num_heads: int = 4
    multi_user: bool = True

    @nn.compact
    def __call__(
        self,
        acoustic_h: jnp.ndarray,
        speaker_embs: jnp.ndarray,
        speaker_mask: Optional[jnp.ndarray] = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Compute frame-level speaker conditioning `(B, T, embed_dim)`, weights, and logits."""
        if speaker_embs.ndim == 2:
            speaker_embs = speaker_embs[:, None, :]
        bsz, t_len, _ = acoustic_h.shape
        k_spk = speaker_embs.shape[1]

        if not self.multi_user:
            # Classic single-user broadcast (slot 0).
            cond = jnp.broadcast_to(speaker_embs[:, :1, :], (bsz, t_len, self.embed_dim))
            weights = jnp.ones((bsz, t_len, 1), dtype=acoustic_h.dtype)
            logits = jnp.zeros((bsz, t_len, 1), dtype=acoustic_h.dtype)
            return cond, weights, logits

        # Unit-norm learnable dummy embedding on the exact same hypersphere as enrolled users.
        dummy_raw = self.param(
            "dummy_embedding",
            nn.initializers.normal(stddev=0.1),
            (1, 1, self.embed_dim),
        )
        dummy = dummy_raw / jnp.sqrt(
            jnp.sum(jnp.square(dummy_raw), axis=-1, keepdims=True) + 1e-12
        )
        dummy_b = jnp.broadcast_to(dummy, (bsz, 1, self.embed_dim))
        keys_raw = jnp.concatenate([dummy_b, speaker_embs], axis=1)  # (B, K+1, D_e)

        if speaker_mask is None:
            valid = jnp.ones((bsz, k_spk), dtype=jnp.bool_)
        else:
            valid = speaker_mask > 0.5
        dummy_valid = jnp.ones((bsz, 1), dtype=jnp.bool_)
        full_valid = jnp.concatenate([dummy_valid, valid], axis=1)  # (B, K+1)

        head_dim = max(self.embed_dim // self.num_heads, 8)
        proj_dim = head_dim * self.num_heads

        h_norm = nn.LayerNorm(name="q_ln")(acoustic_h)
        q = nn.Dense(proj_dim, use_bias=False, name="q_proj")(h_norm)
        k = nn.Dense(proj_dim, use_bias=False, name="k_proj")(keys_raw)
        v = nn.Dense(proj_dim, use_bias=False, name="v_proj")(keys_raw)

        q = q.reshape(bsz, t_len, self.num_heads, head_dim)
        k = k.reshape(bsz, k_spk + 1, self.num_heads, head_dim)
        v = v.reshape(bsz, k_spk + 1, self.num_heads, head_dim)

        # Cosine QK-normalized attention with learnable head temperature prevents
        # norm-mismatch collapse onto the dummy slot.
        q = q / jnp.sqrt(jnp.sum(jnp.square(q), axis=-1, keepdims=True) + 1e-6)
        k = k / jnp.sqrt(jnp.sum(jnp.square(k), axis=-1, keepdims=True) + 1e-6)
        log_scale = self.param(
            "log_scale",
            nn.initializers.constant(math.log(6.0)),
            (1, self.num_heads, 1, 1),
        )
        scale = jnp.minimum(jnp.exp(log_scale), 25.0)
        raw_logits = jnp.einsum("bthd,bkhd->bhtk", q, k) * scale
        mask_bias = jnp.where(full_valid[:, None, None, :], 0.0, -1e9)
        masked_logits = raw_logits + mask_bias
        probs = jax.nn.softmax(masked_logits, axis=-1)  # (B, H, T, K+1)

        ctx = jnp.einsum("bhtk,bkhd->bthd", probs, v)
        ctx = ctx.reshape(bsz, t_len, proj_dim)
        cond = nn.Dense(self.embed_dim, name="out_proj")(ctx)
        mean_weights = jnp.mean(probs, axis=1)  # (B, T, K+1)
        mean_logits = jnp.mean(raw_logits, axis=1)  # (B, T, K+1)
        return cond, mean_weights, mean_logits


class SpeakerModulation(nn.Module):
    """Condition acoustic features `(B, T, D)` on frame-level speaker vector `(B, T, D_e)`.

    Uses normalized, `tanh`-bounded residual conditioning so speaker bias can
    never overwhelm the acoustic residual stream across deep stacks while
    preserving strong gradients into the speaker encoder/adapter from step 1:
      - `gated_film`: `h + sigmoid(gate) * (tanh(gamma) * LN(h) + tanh(beta))`
      - `film`:       `h + tanh(gamma) * LN(h) + tanh(beta)`
      - `concat`:     `h + tanh(Dense([LN(h), LN(cond)]))`
    """

    d_model: int
    conditioning_type: str = "gated_film"

    @nn.compact
    def __call__(self, h: jnp.ndarray, cond: jnp.ndarray) -> jnp.ndarray:
        h_norm = nn.LayerNorm(name="pre_ln")(h)
        c_norm = nn.LayerNorm(name="cond_ln")(cond)
        small_init = nn.initializers.normal(stddev=0.02)
        if self.conditioning_type == "concat":
            delta = nn.Dense(
                self.d_model,
                kernel_init=small_init,
                bias_init=nn.initializers.zeros,
                name="concat_proj",
            )(jnp.concatenate([h_norm, c_norm], axis=-1))
            return h + jnp.tanh(delta)
        if self.conditioning_type == "film":
            gb = nn.Dense(
                2 * self.d_model,
                kernel_init=small_init,
                bias_init=nn.initializers.zeros,
                name="film_proj",
            )(c_norm)
            gamma, beta = jnp.split(gb, 2, axis=-1)
            return h + jnp.tanh(gamma) * h_norm + jnp.tanh(beta)
        if self.conditioning_type == "gated_film":
            gbg = nn.Dense(
                3 * self.d_model,
                kernel_init=small_init,
                bias_init=nn.initializers.zeros,
                name="gated_film_proj",
            )(c_norm)
            gamma, beta, gate = jnp.split(gbg, 3, axis=-1)
            return h + jax.nn.sigmoid(gate) * (
                jnp.tanh(gamma) * h_norm + jnp.tanh(beta)
            )
        raise ValueError(f"Unsupported conditioning_type={self.conditioning_type!r}")


class CausalConv2d(nn.Module):
    """2D time-frequency convolution with bit-exact causal streaming state.

    When `causal=True`:
      - Maintains an explicit `(B, kt - 1, F_in, C_in)` left-frame buffer along
        the time axis (zero lookahead) and symmetric padding along frequency `F`.
      - Offline full-utterance and arbitrary chunk-by-chunk streaming execution
        are mathematically identical (< 1e-5 float32 tolerance).
    When `causal=False`:
      - Standard symmetric `SAME` 2D convolution over `(T, F)` with `next_cache=None`.
    """

    features: int
    kt: int = 3
    kf: int = 5
    sf: int = 1
    causal: bool = True

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        cache: Optional[jnp.ndarray] = None,
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
        bsz, _, f_in, c_in = x.shape
        pad_f_l = (self.kf - 1) // 2
        pad_f_r = self.kf - 1 - pad_f_l
        if self.causal:
            pad_t = self.kt - 1
            if cache is None:
                cache = jnp.zeros((bsz, pad_t, f_in, c_in), dtype=x.dtype)
            x_t = jnp.concatenate([cache, x], axis=1)
            next_cache = x_t[:, -pad_t:, :, :] if pad_t > 0 else cache
            x_pad = jnp.pad(x_t, ((0, 0), (0, 0), (pad_f_l, pad_f_r), (0, 0)))
            y = nn.Conv(
                features=self.features,
                kernel_size=(self.kt, self.kf),
                strides=(1, self.sf),
                padding="VALID",
                name="conv2d",
            )(x_pad)
            return y, next_cache
        pad_t_l = (self.kt - 1) // 2
        pad_t_r = self.kt - 1 - pad_t_l
        x_pad = jnp.pad(x, ((0, 0), (pad_t_l, pad_t_r), (pad_f_l, pad_f_r), (0, 0)))
        y = nn.Conv(
            features=self.features,
            kernel_size=(self.kt, self.kf),
            strides=(1, self.sf),
            padding="VALID",
            name="conv2d",
        )(x_pad)
        return y, None


class DepthwiseConvModule(nn.Module):
    """Conformer depthwise conv module supporting exact causal streaming & non-causal.

    Uses LayerNorm instead of BatchNorm for identical train/eval/streaming behavior.
    """

    d_model: int
    kernel_size: int = 7
    causal: bool = True
    dropout: float = 0.05

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        cache: Optional[jnp.ndarray] = None,
        *,
        deterministic: bool = True,
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
        """Forward pass.

        Args:
          x: `(B, T, D)`.
          cache: When `causal=True`, explicit past tensor `(B, kernel_size - 1, D)`
            or `None` (treated as zeros).

        Returns:
          `(output, next_cache)` where `next_cache` has shape `(B, kernel_size - 1, D)`
          when `causal=True`, else `None`.
        """
        bsz, _, dim = x.shape
        h = nn.LayerNorm(name="pre_ln")(x)
        # Pointwise GLU expansion: D -> 2D -> D
        h = nn.Dense(2 * dim, name="pw1")(h)
        h_a, h_b = jnp.split(h, 2, axis=-1)
        h = h_a * jax.nn.sigmoid(h_b)

        pad_len = self.kernel_size - 1
        if self.causal:
            if cache is None:
                cache = jnp.zeros((bsz, pad_len, dim), dtype=h.dtype)
            h_cat = jnp.concatenate([cache, h], axis=1)
            next_cache = h_cat[:, -pad_len:, :] if pad_len > 0 else cache
            h_conv = nn.Conv(
                features=dim,
                kernel_size=(self.kernel_size,),
                feature_group_count=dim,
                padding="VALID",
                name="dw_conv",
            )(h_cat)
        else:
            next_cache = None
            h_conv = nn.Conv(
                features=dim,
                kernel_size=(self.kernel_size,),
                feature_group_count=dim,
                padding="SAME",
                name="dw_conv",
            )(h)

        h_conv = nn.LayerNorm(name="post_ln")(h_conv)
        h_conv = nn.silu(h_conv)
        h_conv = nn.Dense(dim, name="pw2")(h_conv)
        h_conv = nn.Dropout(rate=self.dropout)(h_conv, deterministic=deterministic)
        return h_conv, next_cache


class StreamingMultiHeadAttention(nn.Module):
    """Multi-head self-attention with exact causal local-window ALiBi or non-causal mode.

    When `causal=True`:
      - Maintains fixed-size KV ring buffer `(k_cache, v_cache)` of shape
        `(B, max_cache_frames, num_heads, head_dim)` and `valid_len` of shape `(B,)`.
      - Every frame `t` attends strictly to `[max(0, t - max_cache_frames), t]`
        with relative-distance ALiBi bias `-slope_h * (t - s)`.
      - Offline (`T` frames at once) and streaming (`T_chunk` frames at a time for
        ANY `T_chunk >= 1`) are mathematically identical!
    """

    d_model: int
    num_heads: int = 4
    causal: bool = True
    max_cache_frames: int = 100
    dropout: float = 0.05

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        cache: Optional[Dict[str, jnp.ndarray]] = None,
        *,
        deterministic: bool = True,
    ) -> Tuple[jnp.ndarray, Optional[Dict[str, jnp.ndarray]]]:
        bsz, t_len, dim = x.shape
        head_dim = dim // self.num_heads
        if head_dim * self.num_heads != dim:
            raise ValueError(f"d_model={dim} must be divisible by num_heads={self.num_heads}")

        h = nn.LayerNorm(name="ln")(x)
        q = nn.Dense(dim, use_bias=False, name="q_proj")(h).reshape(
            bsz, t_len, self.num_heads, head_dim
        )
        k = nn.Dense(dim, use_bias=False, name="k_proj")(h).reshape(
            bsz, t_len, self.num_heads, head_dim
        )
        v = nn.Dense(dim, use_bias=False, name="v_proj")(h).reshape(
            bsz, t_len, self.num_heads, head_dim
        )

        scale = 1.0 / math.sqrt(float(head_dim))
        slopes = _alibi_slopes(self.num_heads)  # (H,)

        if self.causal:
            w = int(self.max_cache_frames)
            if cache is None:
                k_cache = jnp.zeros((bsz, w, self.num_heads, head_dim), dtype=k.dtype)
                v_cache = jnp.zeros((bsz, w, self.num_heads, head_dim), dtype=v.dtype)
                valid_len = jnp.zeros((bsz,), dtype=jnp.int32)
            else:
                k_cache = cache["k"]
                v_cache = cache["v"]
                valid_len = cache["valid_len"]

            k_all = jnp.concatenate([k_cache, k], axis=1)  # (B, W + T, H, d)
            v_all = jnp.concatenate([v_cache, v], axis=1)  # (B, W + T, H, d)
            total_k = w + t_len

            # Relative distance dist[i, j] = (W + i) - j.
            q_pos = jnp.arange(t_len, dtype=jnp.int32)[:, None] + w  # (T, 1)
            k_pos = jnp.arange(total_k, dtype=jnp.int32)[None, :]  # (1, W + T)
            rel_dist = q_pos - k_pos  # (T, W + T)

            # Causal + sliding window: 0 <= rel_dist <= W
            window_ok = (rel_dist >= 0) & (rel_dist <= w)  # (T, W + T)
            # Exclude unpopulated leading zeros in initial cache: k_pos >= W - valid_len
            min_valid_k = (w - valid_len)[:, None, None]  # (B, 1, 1)
            valid_ok = k_pos[None, :, :] >= min_valid_k  # (B, 1, W + T)
            mask = window_ok[None, :, :] & valid_ok  # (B, T, W + T)

            # ALiBi relative distance bias (depends ONLY on rel_dist in [0, W])
            alibi = -slopes[None, :, None, None] * jnp.maximum(rel_dist, 0).astype(
                jnp.float32
            )[None, None, :, :]

            logits = jnp.einsum("bthd,bshd->bhts", q, k_all) * scale + alibi
            logits = jnp.where(mask[:, None, :, :], logits, -1e9)
            probs = jax.nn.softmax(logits, axis=-1)
            probs = nn.Dropout(rate=self.dropout)(probs, deterministic=deterministic)

            ctx = jnp.einsum("bhts,bshd->bthd", probs, v_all)
            next_cache: Optional[Dict[str, jnp.ndarray]] = {
                "k": k_all[:, -w:, :, :],
                "v": v_all[:, -w:, :, :],
                "valid_len": jnp.minimum(valid_len + t_len, w),
            }
        else:
            q_pos = jnp.arange(t_len, dtype=jnp.int32)[:, None]
            k_pos = jnp.arange(t_len, dtype=jnp.int32)[None, :]
            abs_dist = jnp.abs(q_pos - k_pos).astype(jnp.float32)
            alibi = -slopes[None, :, None, None] * abs_dist[None, None, :, :]
            logits = jnp.einsum("bthd,bshd->bhts", q, k) * scale + alibi
            probs = jax.nn.softmax(logits, axis=-1)
            probs = nn.Dropout(rate=self.dropout)(probs, deterministic=deterministic)
            ctx = jnp.einsum("bhts,bshd->bthd", probs, v)
            next_cache = None

        out = nn.Dense(dim, name="out_proj")(ctx.reshape(bsz, t_len, dim))
        out = nn.Dropout(rate=self.dropout)(out, deterministic=deterministic)
        return out, next_cache


class FeedForwardModule(nn.Module):
    """Macaron-style Conformer feed-forward block."""

    d_model: int
    expansion: int = 4
    dropout: float = 0.05

    @nn.compact
    def __call__(self, x: jnp.ndarray, *, deterministic: bool = True) -> jnp.ndarray:
        h = nn.LayerNorm(name="ln")(x)
        h = nn.Dense(self.d_model * self.expansion, name="fc1")(h)
        h = nn.silu(h)
        h = nn.Dropout(rate=self.dropout)(h, deterministic=deterministic)
        h = nn.Dense(self.d_model, name="fc2")(h)
        h = nn.Dropout(rate=self.dropout)(h, deterministic=deterministic)
        return h


class ConditionalConformerBlock(nn.Module):
    """Conditional Conformer block (ICASSP 2023) with exact streaming state."""

    d_model: int
    num_heads: int = 4
    conv_kernel_size: int = 7
    ffn_expansion: int = 4
    causal: bool = True
    max_cache_frames: int = 100
    conditioning_type: str = "gated_film"
    dropout: float = 0.05

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        cond: jnp.ndarray,
        cache: Optional[Dict[str, Any]] = None,
        *,
        deterministic: bool = True,
    ) -> Tuple[jnp.ndarray, Optional[Dict[str, Any]]]:
        attn_cache = None if cache is None else cache.get("attn")
        conv_cache = None if cache is None else cache.get("conv")

        # 1. Half-step FFN
        x = x + 0.5 * FeedForwardModule(
            self.d_model, self.ffn_expansion, self.dropout, name="ffn1"
        )(x, deterministic=deterministic)

        # 2. In-block speaker modulation before attention & convolution
        x = SpeakerModulation(
            self.d_model, self.conditioning_type, name="spk_mod"
        )(x, cond)

        # 3. Multi-head self-attention (causal sliding-window ALiBi or full)
        attn_out, next_attn = StreamingMultiHeadAttention(
            d_model=self.d_model,
            num_heads=self.num_heads,
            causal=self.causal,
            max_cache_frames=self.max_cache_frames,
            dropout=self.dropout,
            name="mhsa",
        )(x, attn_cache, deterministic=deterministic)
        x = x + attn_out

        # 4. Depthwise convolution module
        conv_out, next_conv = DepthwiseConvModule(
            d_model=self.d_model,
            kernel_size=self.conv_kernel_size,
            causal=self.causal,
            dropout=self.dropout,
            name="conv",
        )(x, conv_cache, deterministic=deterministic)
        x = x + conv_out

        # 5. Second half-step FFN (pure Pre-LN residual stream — no per-block
        # Post-LN, preventing static speaker bias from attenuating time-variation)
        x = x + 0.5 * FeedForwardModule(
            self.d_model, self.ffn_expansion, self.dropout, name="ffn2"
        )(x, deterministic=deterministic)

        next_cache = {"attn": next_attn, "conv": next_conv} if self.causal else None
        return x, next_cache


class StreamingLSTMStack(nn.Module):
    """Multi-layer unidirectional (causal) or bidirectional (offline) LSTM stack."""

    d_model: int
    num_layers: int = 3
    causal: bool = True
    conditioning_type: str = "gated_film"
    dropout: float = 0.05
    multi_user: bool = True
    attention_heads: int = 4

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        cond_init: jnp.ndarray,
        cache: Optional[Dict[str, Any]] = None,
        *,
        speaker_embs: Optional[jnp.ndarray] = None,
        speaker_mask: Optional[jnp.ndarray] = None,
        deterministic: bool = True,
    ) -> Tuple[jnp.ndarray, Optional[Dict[str, Any]], Optional[jnp.ndarray], Optional[jnp.ndarray]]:
        bsz = x.shape[0]
        h = x
        next_layers: Dict[str, Tuple[jnp.ndarray, jnp.ndarray]] = {}
        last_weights: Optional[jnp.ndarray] = None
        all_logits = []

        for idx in range(self.num_layers):
            if idx == 0 or speaker_embs is None:
                cond_l = cond_init
            else:
                cond_l, spk_w, spk_logits = AttentiveSpeakerPool(
                    embed_dim=int(speaker_embs.shape[-1]),
                    num_heads=self.attention_heads,
                    multi_user=self.multi_user,
                    name=f"speaker_pool_{idx}",
                )(h, speaker_embs, speaker_mask)
                last_weights = spk_w
                all_logits.append(spk_logits)
            h = SpeakerModulation(
                self.d_model, self.conditioning_type, name=f"spk_mod_{idx}"
            )(h, cond_l)
            h_in = nn.LayerNorm(name=f"ln_{idx}")(h)
            if self.causal:
                cell = nn.OptimizedLSTMCell(features=self.d_model, name=f"lstm_{idx}")
                if cache is None or f"layer_{idx}" not in cache:
                    carry = (
                        jnp.zeros((bsz, self.d_model), dtype=h.dtype),
                        jnp.zeros((bsz, self.d_model), dtype=h.dtype),
                    )
                else:
                    carry = cache[f"layer_{idx}"]
                # Scan over time axis using Flax nn.RNN
                rnn = nn.RNN(cell, return_carry=True, name=f"rnn_{idx}")
                carry, out = rnn(h_in, initial_carry=carry)
                next_layers[f"layer_{idx}"] = carry
                h = h + nn.Dropout(rate=self.dropout)(out, deterministic=deterministic)
            else:
                fwd_cell = nn.OptimizedLSTMCell(
                    features=self.d_model // 2, name=f"fwd_lstm_{idx}"
                )
                bwd_cell = nn.OptimizedLSTMCell(
                    features=self.d_model // 2, name=f"bwd_lstm_{idx}"
                )
                fwd_out = nn.RNN(fwd_cell, name=f"fwd_rnn_{idx}")(h_in)
                bwd_out = nn.RNN(bwd_cell, reverse=True, name=f"bwd_rnn_{idx}")(h_in)
                h = h + nn.Dropout(rate=self.dropout)(
                    jnp.concatenate([fwd_out, bwd_out], axis=-1),
                    deterministic=deterministic,
                )

        mean_logits = jnp.mean(jnp.stack(all_logits, axis=0), axis=0) if all_logits else None
        return h, (next_layers if self.causal else None), last_weights, mean_logits
