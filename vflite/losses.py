"""Multi-objective JAX loss functions for VoiceFilter-Lite V1 & V2.

Includes:
  - Asymmetric L2 Loss (Wang et al., Interspeech 2020): penalizes over-suppression
    (`pred < target`) more heavily than under-suppression to prevent ASR deletions.
  - Compressed Complex-STFT + Magnitude Loss (for `waveform_crm`).
  - Differentiable Whisper/Qwen-128 & Kaldi-80 Mel consistency loss (for `stft_mag`
    and `waveform_crm` so models directly optimize downstream ASR feature fidelity).
  - Target-Absent suppression penalty & Adaptive Noise-Type BCE loss.
  - Safe SI-SDR waveform loss (skips silent/target-absent examples cleanly).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import jax
import jax.numpy as jnp

from vflite.audio_frontend import (
    build_mel_filterbank,
    make_analysis_window,
    make_cola_synthesis_window,
    preemphasis_magnitude_response,
)
from vflite.configs import VFLiteConfig


def asymmetric_l2_loss(
    pred: jnp.ndarray,
    target: jnp.ndarray,
    alpha: float = 2.0,
    mask: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """VoiceFilter-Lite asymmetric L2 loss penalizing over-suppression by `alpha`."""
    diff = pred - target
    # Over-suppression occurs when pred < target (diff < 0).
    weights = jnp.where(diff < 0.0, jnp.asarray(alpha, dtype=diff.dtype), 1.0)
    sq = weights * jnp.square(diff)
    if mask is not None:
        sq = sq * mask
        return jnp.sum(sq) / jnp.maximum(jnp.sum(mask), 1.0)
    return jnp.mean(sq)


def complex_compressed_stft_loss(
    pred_ri: jnp.ndarray,
    target_ri: jnp.ndarray,
    *,
    asymmetric_alpha: float = 2.0,
    complex_weight: float = 1.0,
    mag_weight: float = 1.0,
    eps: float = 1e-7,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Combined complex RI L2 loss and asymmetric compressed magnitude loss."""
    c_loss = jnp.mean(jnp.square(pred_ri - target_ri))
    pred_mag = jnp.sqrt(
        jnp.square(pred_ri[..., 0]) + jnp.square(pred_ri[..., 1]) + eps * eps
    )
    tgt_mag = jnp.sqrt(
        jnp.square(target_ri[..., 0]) + jnp.square(target_ri[..., 1]) + eps * eps
    )
    m_loss = asymmetric_l2_loss(pred_mag, tgt_mag, alpha=asymmetric_alpha)
    return complex_weight * c_loss, mag_weight * m_loss


def differentiable_asr_mel_loss(
    pred_mag_linear: jnp.ndarray,
    target_mag_linear: jnp.ndarray,
    *,
    n_fft: int = 512,
    sample_rate: int = 16000,
    asymmetric_alpha: float = 2.0,
) -> jnp.ndarray:
    """Joint Whisper/Qwen-128 + Kaldi-80 log-Mel asymmetric consistency loss.

    Supervises universal STFT magnitude outputs directly in both mainstream
    downstream ASR feature spaces (128-Mel Slaney + 80-Mel preemphasized HTK).
    """
    fb_whisper = jnp.asarray(
        build_mel_filterbank(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_mels=128,
            fmin=0.0,
            fmax=float(sample_rate) / 2.0,
            htk=False,
            norm="slaney",
        )
    )
    fb_kaldi = jnp.asarray(
        build_mel_filterbank(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_mels=80,
            fmin=20.0,
            fmax=7600.0,
            htk=True,
            norm=None,
        )
    )
    preemph_gain = jnp.asarray(
        preemphasis_magnitude_response(n_fft=n_fft, preemph=0.97)
    )

    p_pow = jnp.square(jnp.maximum(pred_mag_linear, 0.0))
    t_pow = jnp.square(jnp.maximum(target_mag_linear, 0.0))

    # Power-law compressed Mel consistency (0.15 on power == 0.30 on amplitude):
    # smooth bounded gradients even on silence/target-absent bins, matching the
    # exact numerical scale of `complex_compressed_stft_loss` without 1/x spikes.
    eps_pow = 1e-6
    p_wmel = jnp.power(jnp.matmul(p_pow, fb_whisper) + eps_pow, 0.15)
    t_wmel = jnp.power(jnp.matmul(t_pow, fb_whisper) + eps_pow, 0.15)
    loss_whisper = asymmetric_l2_loss(p_wmel, t_wmel, alpha=asymmetric_alpha)

    p_kpow = jnp.square(jnp.maximum(pred_mag_linear, 0.0) * preemph_gain)
    t_kpow = jnp.square(jnp.maximum(target_mag_linear, 0.0) * preemph_gain)
    p_kmel = jnp.power(jnp.matmul(p_kpow, fb_kaldi) + eps_pow, 0.15)
    t_kmel = jnp.power(jnp.matmul(t_kpow, fb_kaldi) + eps_pow, 0.15)
    loss_kaldi = asymmetric_l2_loss(p_kmel, t_kmel, alpha=asymmetric_alpha)

    return 0.5 * (loss_whisper + loss_kaldi)


def compressed_crm_to_wav_jax(
    comp_ri: jnp.ndarray,
    *,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    window: str = "hann",
    power: float = 0.3,
    eps: float = 1e-7,
) -> jnp.ndarray:
    """Differentiable JAX causal COLA-normalized inverse STFT for `(B, T, F, 2)`."""
    re = comp_ri[..., 0]
    im = comp_ri[..., 1]
    mag_c = jnp.sqrt(re * re + im * im + eps * eps)
    scale = jnp.power(jnp.maximum(mag_c, eps), (1.0 / power) - 1.0)
    spec = jax.lax.complex(re * scale, im * scale)  # (B, T, F)

    w_a = make_analysis_window(win_length, window=window)
    w_s = jnp.asarray(make_cola_synthesis_window(w_a, hop_length), dtype=jnp.float32)
    frames = jnp.fft.irfft(spec, n=n_fft, axis=-1)[..., :win_length] * w_s  # (B, T, W)

    bsz, t_len, _ = frames.shape
    total_len = (t_len - 1) * hop_length + win_length
    idx = (
        jnp.arange(t_len, dtype=jnp.int32)[:, None] * hop_length
        + jnp.arange(win_length, dtype=jnp.int32)[None, :]
    )  # (T, W)
    wav_pad = jnp.zeros((bsz, total_len), dtype=jnp.float32).at[:, idx].add(frames)
    pad_left = win_length - hop_length
    return wav_pad[:, pad_left : pad_left + t_len * hop_length]


def safe_si_sdr_loss(
    pred_wav: jnp.ndarray,
    target_wav: jnp.ndarray,
    target_present: jnp.ndarray,
    eps: float = 1e-8,
) -> jnp.ndarray:
    """Negative SI-SDR (in dB) masked strictly to target-present examples."""
    pred_zm = pred_wav - jnp.mean(pred_wav, axis=-1, keepdims=True)
    tgt_zm = target_wav - jnp.mean(target_wav, axis=-1, keepdims=True)

    dot = jnp.sum(pred_zm * tgt_zm, axis=-1, keepdims=True)
    tgt_energy = jnp.sum(jnp.square(tgt_zm), axis=-1, keepdims=True) + eps
    proj = (dot / tgt_energy) * tgt_zm
    noise = pred_zm - proj

    ratio = (jnp.sum(jnp.square(proj), axis=-1) + eps) / (
        jnp.sum(jnp.square(noise), axis=-1) + eps
    )
    si_sdr = 10.0 * jnp.log10(jnp.maximum(ratio, eps))
    # Clamp extreme outliers for training stability.
    si_sdr = jnp.clip(si_sdr, -30.0, 30.0)

    mask = target_present.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(mask), 1.0)
    return -jnp.sum(si_sdr * mask) / denom


def compute_vflite_loss(
    cfg: VFLiteConfig,
    outputs: Dict[str, jnp.ndarray],
    target_features: jnp.ndarray,
    *,
    target_present: jnp.ndarray,
    has_speech_interferer: Optional[jnp.ndarray] = None,
    target_slot: Optional[jnp.ndarray] = None,
    speaker_mask: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Compute unified multi-objective loss and per-term diagnostic metrics."""
    lcfg = cfg.loss
    acfg = cfg.audio
    mode = cfg.model.output_mode
    enhanced = outputs["enhanced"]

    metrics: Dict[str, jnp.ndarray] = {}
    total = jnp.asarray(0.0, dtype=jnp.float32)

    present_mask = target_present.astype(jnp.float32)
    absent_mask = 1.0 - present_mask

    if mode == "waveform_crm":
        c_loss, m_loss = complex_compressed_stft_loss(
            enhanced,
            target_features,
            asymmetric_alpha=lcfg.asymmetric_alpha,
            complex_weight=lcfg.complex_weight,
            mag_weight=lcfg.spectral_weight,
            eps=acfg.eps,
        )
        metrics["loss_complex"] = c_loss
        metrics["loss_mag"] = m_loss
        total = total + c_loss + m_loss

        if lcfg.mel_consistency_weight > 0.0:
            pred_mc = jnp.sqrt(
                jnp.square(enhanced[..., 0]) + jnp.square(enhanced[..., 1]) + acfg.eps**2
            )
            tgt_mc = jnp.sqrt(
                jnp.square(target_features[..., 0])
                + jnp.square(target_features[..., 1])
                + acfg.eps**2
            )
            inv_p = 1.0 / acfg.power_compression
            pred_lin = jnp.power(jnp.maximum(pred_mc, acfg.eps), inv_p)
            tgt_lin = jnp.power(jnp.maximum(tgt_mc, acfg.eps), inv_p)
            mel_l = differentiable_asr_mel_loss(
                pred_lin,
                tgt_lin,
                n_fft=acfg.n_fft,
                sample_rate=acfg.sample_rate,
                asymmetric_alpha=lcfg.asymmetric_alpha,
            )
            metrics["loss_mel"] = mel_l
            total = total + lcfg.mel_consistency_weight * mel_l

        if lcfg.si_sdr_weight > 0.0:
            pred_wav = compressed_crm_to_wav_jax(
                enhanced,
                n_fft=acfg.n_fft,
                win_length=acfg.win_length,
                hop_length=acfg.hop_length,
                window=acfg.window,
                power=acfg.power_compression,
                eps=acfg.eps,
            )
            tgt_wav = compressed_crm_to_wav_jax(
                target_features,
                n_fft=acfg.n_fft,
                win_length=acfg.win_length,
                hop_length=acfg.hop_length,
                window=acfg.window,
                power=acfg.power_compression,
                eps=acfg.eps,
            )
            sisdr_l = safe_si_sdr_loss(pred_wav, tgt_wav, present_mask)
            metrics["loss_sisdr"] = sisdr_l
            total = total + lcfg.si_sdr_weight * sisdr_l

    elif mode == "stft_mag":
        spec_l = asymmetric_l2_loss(
            enhanced, target_features, alpha=lcfg.asymmetric_alpha
        )
        metrics["loss_spec"] = spec_l
        total = total + lcfg.spectral_weight * spec_l

        if lcfg.mel_consistency_weight > 0.0:
            inv_p = 1.0 / acfg.power_compression
            pred_lin = jnp.power(jnp.maximum(enhanced, acfg.eps), inv_p)
            tgt_lin = jnp.power(jnp.maximum(target_features, acfg.eps), inv_p)
            mel_l = differentiable_asr_mel_loss(
                pred_lin,
                tgt_lin,
                n_fft=acfg.n_fft,
                sample_rate=acfg.sample_rate,
                asymmetric_alpha=lcfg.asymmetric_alpha,
            )
            metrics["loss_mel"] = mel_l
            total = total + lcfg.mel_consistency_weight * mel_l

    elif mode in ("mel128", "mel80"):
        mel_l = asymmetric_l2_loss(
            enhanced, target_features, alpha=lcfg.asymmetric_alpha
        )
        metrics["loss_mel"] = mel_l
        total = total + lcfg.spectral_weight * mel_l

    else:
        raise ValueError(f"Unsupported output_mode={mode!r}")

    # Target-absent silence enforcement (prevents leaking interferer when target is absent)
    if lcfg.target_absent_weight > 0.0:
        if mode in ("mel128", "mel80"):
            absent_err = jnp.mean(
                jnp.square(enhanced - target_features),
                axis=tuple(range(1, enhanced.ndim)),
            )
        else:
            absent_err = jnp.mean(
                jnp.square(enhanced), axis=tuple(range(1, enhanced.ndim))
            )
        absent_l = jnp.sum(absent_err * absent_mask) / jnp.maximum(
            jnp.sum(absent_mask), 1.0
        )
        metrics["loss_target_absent"] = absent_l
        total = total + lcfg.target_absent_weight * absent_l

    # Adaptive suppression noise-type binary cross-entropy loss
    if (
        cfg.model.adaptive_suppression
        and lcfg.noise_type_weight > 0.0
        and has_speech_interferer is not None
        and "noise_type_logits" in outputs
    ):
        logits = outputs["noise_type_logits"]  # (B, T, 1)
        labels = has_speech_interferer.astype(jnp.float32)[:, None, None]
        labels = jnp.broadcast_to(labels, logits.shape)
        bce = jnp.mean(
            jnp.maximum(logits, 0.0)
            - logits * labels
            + jnp.log1p(jnp.exp(-jnp.abs(logits)))
        )
        metrics["loss_noise_type"] = bce
        total = total + lcfg.noise_type_weight * bce

    # Multi-user contextual speaker-selection auxiliary cross-entropy loss
    # (Rikhye et al., ASRU 2021 / Odyssey 2022): supervises slot 0 (dummy) on
    # target-absent utterances and slot (1 + target_idx) on active target frames.
    if (
        cfg.speaker.multi_user
        and lcfg.speaker_attn_weight > 0.0
        and target_slot is not None
        and "speaker_attn_logits" in outputs
    ):
        spk_logits = outputs["speaker_attn_logits"]  # (B, T, K+1)
        bsz, t_len, k_plus_1 = spk_logits.shape
        if speaker_mask is not None:
            valid = jnp.concatenate(
                [jnp.ones((bsz, 1), dtype=jnp.bool_), speaker_mask > 0.5], axis=1
            )
            spk_logits = jnp.where(valid[:, None, :], spk_logits, -1e9)
        log_probs = jax.nn.log_softmax(spk_logits, axis=-1)  # (B, T, K+1)
        slot_idx = jnp.clip(target_slot.astype(jnp.int32), 0, k_plus_1 - 1)
        nll = -jnp.take_along_axis(
            log_probs, slot_idx[:, None, None], axis=-1
        ).squeeze(-1)  # (B, T)

        # Weight all frames when target is absent; weight active speech frames
        # when target is present so silent pauses do not fight the dummy slot.
        if mode == "waveform_crm":
            tgt_e = jnp.sqrt(
                jnp.mean(
                    jnp.square(target_features[..., 0])
                    + jnp.square(target_features[..., 1]),
                    axis=-1,
                )
                + 1e-8
            )
        elif mode == "stft_mag":
            tgt_e = jnp.sqrt(jnp.mean(jnp.square(target_features), axis=-1) + 1e-8)
        else:
            tgt_e = jnp.ones((bsz, t_len), dtype=jnp.float32)
        utt_mean_e = jnp.mean(tgt_e, axis=-1, keepdims=True) + 1e-6
        active_frame = (tgt_e > 0.25 * utt_mean_e).astype(jnp.float32)
        frame_w = jnp.where(
            present_mask[:, None] > 0.5, active_frame, jnp.ones_like(active_frame)
        )
        attn_ce = jnp.sum(nll * frame_w) / jnp.maximum(jnp.sum(frame_w), 1.0)
        metrics["loss_spk_attn"] = attn_ce
        total = total + lcfg.speaker_attn_weight * attn_ce

    metrics["loss_total"] = total
    return total, metrics


def make_cosine_warmup_schedule(
    learning_rate: float,
    min_learning_rate: float,
    warmup_steps: int,
    total_steps: int,
):
    """Build optax warmup + cosine decay schedule."""
    import optax

    decay_steps = max(total_steps - warmup_steps, 1)
    return optax.warmup_cosine_decay_schedule(
        init_value=min_learning_rate * 0.1,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        end_value=min_learning_rate,
    )
