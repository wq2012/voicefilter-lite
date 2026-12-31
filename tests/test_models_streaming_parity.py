"""Exact offline vs. chunk-by-chunk streaming parity tests for all causal models."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vflite.configs import AudioConfig, ModelConfig, SpeakerConfig, VFLiteConfig
from vflite.models import VoiceFilterLite, init_streaming_cache


def _make_small_cfg(
    *,
    backbone: str = "cond_conformer",
    output_mode: str = "waveform_crm",
    causal: bool = True,
    multi_user: bool = True,
    use_adapter: bool = True,
    enable_aec: bool = False,
) -> VFLiteConfig:
    cfg = VFLiteConfig(
        name="test_small",
        audio=AudioConfig(n_fft=64, win_length=40, hop_length=16, n_mels=128),
        speaker=SpeakerConfig(
            default_encoder="flaxspeaker_base",
            embedding_dim=32,
            encoder_dims={"flaxspeaker_base": 32, "wespeaker_campplus": 24},
            use_adapter=use_adapter,
            adapter_dim=16,
            multi_user=multi_user,
            max_enrolled_speakers=4,
            attention_heads=2,
        ),
        model=ModelConfig(
            backbone=backbone,
            output_mode=output_mode,
            causal=causal,
            d_model=32,
            num_layers=2,
            num_heads=2,
            conv_kernel_size=5,
            ffn_expansion=2,
            dropout=0.0,
            max_attention_cache_frames=12,
            conditioning_type="gated_film",
            adaptive_suppression=True,
            enable_aec=enable_aec,
        ),
    )
    cfg.validate()
    return cfg


@pytest.mark.parametrize(
    "backbone,output_mode,enable_aec",
    [
        ("cond_conformer", "waveform_crm", False),
        ("cond_conformer", "stft_mag", False),
        ("cond_conformer", "mel128", False),
        ("lstm", "stft_mag", False),
        ("lstm", "waveform_crm", False),
        ("cond_conformer", "waveform_crm", True),
    ],
)
def test_causal_streaming_matches_offline_bit_consistently(
    backbone, output_mode, enable_aec
):
    cfg = _make_small_cfg(
        backbone=backbone,
        output_mode=output_mode,
        causal=True,
        multi_user=True,
        use_adapter=True,
        enable_aec=enable_aec,
    )
    model = VoiceFilterLite(cfg=cfg)

    rng = np.random.default_rng(42)
    bsz = 2
    chunks = [1, 3, 5, 11, 17]  # uneven chunks exceeding max_attention_cache_frames=12
    total_t = sum(chunks)

    if output_mode == "waveform_crm":
        shape = (bsz, total_t, cfg.audio.freq_bins, 2)
    elif output_mode == "stft_mag":
        shape = (bsz, total_t, cfg.audio.freq_bins)
    else:
        shape = (bsz, total_t, 128)

    noisy = jnp.asarray(rng.normal(0.0, 0.3, size=shape).astype(np.float32))
    if output_mode == "stft_mag":
        noisy = jnp.abs(noisy)
    ref = (
        jnp.asarray(rng.normal(0.0, 0.2, size=shape).astype(np.float32))
        if enable_aec
        else None
    )
    spk = jnp.asarray(rng.normal(0.0, 1.0, size=(bsz, 4, 32)).astype(np.float32))
    spk_mask = jnp.asarray([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=jnp.float32)

    variables = model.init(
        jax.random.PRNGKey(0),
        noisy,
        spk,
        spk_mask,
        ref_features=ref,
        deterministic=True,
    )

    offline_out, _ = model.apply(
        variables, noisy, spk, spk_mask, ref_features=ref, deterministic=True
    )

    cache = init_streaming_cache(cfg, batch_size=bsz)
    stream_outs = []
    cursor = 0
    for c_len in chunks:
        n_chunk = noisy[:, cursor : cursor + c_len]
        r_chunk = None if ref is None else ref[:, cursor : cursor + c_len]
        cursor += c_len
        out_c, cache = model.apply(
            variables,
            n_chunk,
            spk,
            spk_mask,
            ref_features=r_chunk,
            cache=cache,
            deterministic=True,
        )
        stream_outs.append(out_c["enhanced"])

    stream_full = jnp.concatenate(stream_outs, axis=1)
    max_diff = float(jnp.max(jnp.abs(offline_out["enhanced"] - stream_full)))
    assert max_diff < 1e-4, (
        f"Streaming vs offline mismatch for {backbone}/{output_mode}/aec={enable_aec}: "
        f"max_diff={max_diff}"
    )


@pytest.mark.parametrize("backbone", ["cond_conformer", "lstm"])
def test_noncausal_offline_models(backbone):
    cfg = _make_small_cfg(backbone=backbone, output_mode="waveform_crm", causal=False)
    model = VoiceFilterLite(cfg=cfg)
    noisy = jnp.ones((2, 20, cfg.audio.freq_bins, 2), dtype=jnp.float32) * 0.1
    spk = jnp.ones((2, 4, 32), dtype=jnp.float32)
    mask = jnp.ones((2, 4), dtype=jnp.float32)
    variables = model.init(jax.random.PRNGKey(1), noisy, spk, mask, deterministic=True)
    out, cache = model.apply(variables, noisy, spk, mask, deterministic=True)
    assert cache is None
    assert out["enhanced"].shape == noisy.shape


def test_scheme_b_swappable_speaker_adapters_share_backbone():
    cfg = _make_small_cfg(use_adapter=True)
    model = VoiceFilterLite(cfg=cfg)
    noisy = jnp.ones((1, 10, cfg.audio.freq_bins, 2), dtype=jnp.float32) * 0.1
    spk_flax = jnp.ones((1, 4, 32), dtype=jnp.float32)
    spk_we = jnp.ones((1, 4, 24), dtype=jnp.float32)
    mask = jnp.ones((1, 4), dtype=jnp.float32)

    vars_flax = model.init(
        jax.random.PRNGKey(0),
        noisy,
        spk_flax,
        mask,
        encoder_name="flaxspeaker_base",
        deterministic=True,
    )
    vars_we = model.init(
        jax.random.PRNGKey(1),
        noisy,
        spk_we,
        mask,
        encoder_name="wespeaker_campplus",
        deterministic=True,
    )
    # Merge both adapters onto the same shared backbone parameters.
    shared_params = dict(vars_flax["params"])
    shared_params["speaker_adapter_wespeaker_campplus"] = vars_we["params"][
        "speaker_adapter_wespeaker_campplus"
    ]
    out_a, _ = model.apply(
        {"params": shared_params},
        noisy,
        spk_flax,
        mask,
        encoder_name="flaxspeaker_base",
        deterministic=True,
    )
    out_b, _ = model.apply(
        {"params": shared_params},
        noisy,
        spk_we,
        mask,
        encoder_name="wespeaker_campplus",
        deterministic=True,
    )
    assert out_a["enhanced"].shape == noisy.shape
    assert out_b["enhanced"].shape == noisy.shape


def test_adaptive_suppression_zero_is_exact_identity():
    cfg = _make_small_cfg(output_mode="waveform_crm", causal=True)
    model = VoiceFilterLite(cfg=cfg)
    rng = np.random.default_rng(3)
    noisy = jnp.asarray(rng.normal(0.0, 0.2, (1, 8, cfg.audio.freq_bins, 2)).astype(np.float32))
    spk = jnp.ones((1, 4, 32), dtype=jnp.float32)
    mask = jnp.ones((1, 4), dtype=jnp.float32)
    variables = model.init(jax.random.PRNGKey(0), noisy, spk, mask, deterministic=True)
    out, _ = model.apply(
        variables,
        noisy,
        spk,
        mask,
        suppression_strength=0.0,
        deterministic=True,
    )
    assert float(jnp.max(jnp.abs(out["enhanced"] - noisy))) < 1e-6
