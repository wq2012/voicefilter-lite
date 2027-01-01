"""End-to-end stateful ONNX FP32/INT8 export and zero-JAX runtime parity tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vflite.configs import AudioConfig, ModelConfig, SpeakerConfig, VFLiteConfig
from vflite.models import VoiceFilterLite


def _has_export_deps() -> bool:
    try:
        import tensorflow  # noqa: F401
        import tf2onnx  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _has_export_deps(), reason="tensorflow/tf2onnx not installed")
@pytest.mark.parametrize("output_mode,causal", [("waveform_crm", True), ("stft_mag", False)])
def test_onnx_export_and_zero_jax_streaming_runtime(tmp_path, output_mode, causal):
    from vflite.export import export_to_onnx
    from vflite.runtime import ONNXVoiceFilterLite

    cfg = VFLiteConfig(
        name=f"export_{output_mode}_{causal}",
        audio=AudioConfig(n_fft=64, win_length=40, hop_length=16),
        speaker=SpeakerConfig(
            default_encoder="flaxspeaker_base",
            embedding_dim=16,
            encoder_dims={"flaxspeaker_base": 16},
            use_adapter=True,
            adapter_dim=8,
            multi_user=True,
            max_enrolled_speakers=2,
            attention_heads=2,
        ),
        model=ModelConfig(
            backbone="cond_conformer",
            output_mode=output_mode,
            causal=causal,
            d_model=16,
            num_layers=1,
            num_heads=2,
            conv_kernel_size=3,
            ffn_expansion=2,
            dropout=0.0,
            max_attention_cache_frames=6,
            enable_aec=False,
        ),
    )
    cfg.validate()
    model = VoiceFilterLite(cfg=cfg)

    shape = (
        (1, 8, cfg.audio.freq_bins, 2)
        if output_mode == "waveform_crm"
        else (1, 8, cfg.audio.freq_bins)
    )
    dummy_noisy = jnp.ones(shape, dtype=jnp.float32) * 0.1
    dummy_spk = jnp.ones((1, 2, 16), dtype=jnp.float32)
    dummy_mask = jnp.ones((1, 2), dtype=jnp.float32)
    params = model.init(
        jax.random.PRNGKey(0), dummy_noisy, dummy_spk, dummy_mask, deterministic=True
    )["params"]

    report = export_to_onnx(cfg, params, tmp_path / "exp", export_int8=True, sample_frames=10)
    assert report.fp32_max_abs_diff is not None and report.fp32_max_abs_diff < 1e-4
    assert report.fp32_cosine_fidelity is not None and report.fp32_cosine_fidelity > 0.9999
    assert report.onnx_int8_path is not None

    runner = ONNXVoiceFilterLite(report.onnx_fp32_path, cfg)
    rng = np.random.default_rng(123)
    wav = rng.normal(0.0, 0.2, size=(16 * 12,)).astype(np.float32)
    emb = rng.normal(0.0, 1.0, size=(2, 16)).astype(np.float32)

    offline_res = runner.enhance(wav, emb, asr_targets=["whisper_128", "kaldi_80"])
    assert "waveform" in offline_res
    assert "asr_whisper_128" in offline_res
    assert "asr_kaldi_80" in offline_res

    if causal:
        # Verify chunk-by-chunk ONNX streaming matches full-utterance ONNX!
        state = runner.init_stream_state(batch_size=1)
        chunks_out = []
        step = 16 * 3
        for pos in range(0, wav.shape[0], step):
            r, state = runner.enhance_chunk(wav[pos : pos + step], emb, state)
            chunks_out.append(r["waveform"])
        tail = runner.stft.flush_synthesis(state.stft_state)
        stream_wav = np.concatenate(chunks_out + [tail], axis=0)[runner.stft.pad_left :]
        stream_wav = stream_wav[: wav.shape[0]]
        diff = float(np.max(np.abs(offline_res["waveform"] - stream_wav)))
        assert diff < 1e-4, f"ONNX streaming vs offline waveform diff too large: {diff}"


def test_pretrained_model_registry_and_cli_info(capsys):
    import json

    from vflite import PRETRAINED_VFLITE_MODELS
    from vflite.__main__ import main as cli_main

    assert "v1_conformer_wav_causal_perm" in PRETRAINED_VFLITE_MODELS
    assert "v2_joint_aec_wav_causal_full" in PRETRAINED_VFLITE_MODELS
    assert "v1_scheme_b_adapter_wespeaker_campplus" in PRETRAINED_VFLITE_MODELS
    for mid, spec in PRETRAINED_VFLITE_MODELS.items():
        assert spec.model_id == mid
        assert spec.onnx_fp32_filename.endswith("model_fp32.onnx")
        assert spec.onnx_int8_filename.endswith("model_int8.onnx")
        assert spec.config_filename.endswith("config.yml")

    cli_main(["info"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["package"] == "vflite"
    assert "v1_conformer_wav_causal_perm" in payload["pretrained_models"]
    assert "flaxspeaker_base" in payload["speaker_encoders"]
    assert "wespeaker_ecapa1024" in payload["speaker_encoders"]


def test_zero_audio_scheme_b_adapter_alignment():
    from vflite.adapter_align import align_swappable_speaker_adapter
    from vflite.layers import SwappableSpeakerAdapter

    rng = np.random.default_rng(7)
    ad = SwappableSpeakerAdapter(adapter_dim=32)
    base_params = ad.init(jax.random.PRNGKey(0), jnp.ones((2, 64), dtype=jnp.float32))["params"]

    # Synthetic correlated 80-D source encoder preserving full 64-D subspace + mild noise
    y = rng.normal(size=(300, 64)).astype(np.float32)
    y /= np.linalg.norm(y, axis=-1, keepdims=True)
    proj = rng.normal(size=(64, 80)).astype(np.float32)
    x = y @ proj + 0.05 * rng.normal(size=(300, 80)).astype(np.float32)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)

    aligned, metrics = align_swappable_speaker_adapter(
        base_params,
        x,
        y,
        adapter_dim=32,
        ridge_lambda=0.1,
        refine_steps=20,
        val_fraction=0.2,
    )
    assert aligned["proj_in"]["kernel"].shape == (80, 32)
    assert metrics["closed_form_val_cos_128d"] > 0.90
    assert metrics["final_val_cos_128d"] > 0.90
