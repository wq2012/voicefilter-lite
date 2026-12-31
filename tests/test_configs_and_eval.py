"""Tests for YAML configs, evaluation metrics, and live ONNX speaker encoders."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from vflite.configs import VFLiteConfig
from vflite.evaluation import (
    compute_si_sdr,
    compute_target_absent_suppression_db,
    compute_wer,
)
from vflite.speakers import ONNXSpeakerEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_yaml_configs_load_and_validate():
    config_paths = sorted((REPO_ROOT / "configs").glob("*.yml"))
    assert len(config_paths) >= 7
    for path in config_paths:
        cfg = VFLiteConfig.load_yaml(path)
        cfg.validate()


def test_si_sdr_and_target_absent_suppression():
    t = np.linspace(0, 1.0, 16000, dtype=np.float32)
    ref = np.sin(2.0 * np.pi * 220.0 * t)
    noisy = ref + 0.1 * np.cos(2.0 * np.pi * 660.0 * t)
    clean_score = compute_si_sdr(ref * 2.5, ref)  # scale-invariant!
    noisy_score = compute_si_sdr(noisy, ref)
    assert clean_score > 60.0
    assert 15.0 < noisy_score < 25.0

    supp_db = compute_target_absent_suppression_db(noisy, noisy * 0.1)
    assert np.isclose(supp_db, 20.0, atol=1e-4)


def test_wer_breakdown():
    stats = compute_wer(
        ["hello world how are you", "target speaker extraction"],
        ["hello earth are you today", "target speaker extraction"],
    )
    # utt1: 1 sub (world->earth), 1 del (how), 1 ins (today); utt2: 0 err; ref_words=8
    assert stats.substitutions == 1
    assert stats.deletions == 1
    assert stats.insertions == 1
    assert stats.ref_words == 8
    assert np.isclose(stats.wer, 3.0 / 8.0)


def test_live_flaxspeaker_onnx_encoder_if_present():
    env_dir = os.environ.get("VFLITE_LOCAL_FLAXSPEAKER_DIR", "")
    if not env_dir or not (Path(env_dir) / "model_int8.onnx").is_file():
        pytest.skip("Set VFLITE_LOCAL_FLAXSPEAKER_DIR to run local ONNX encoder check.")

    enc = ONNXSpeakerEncoder.from_pretrained("flaxspeaker_base", local_model_dir=env_dir)
    rng = np.random.default_rng(0)
    t = np.linspace(0, 2.0, 32000, dtype=np.float32)
    wav_a = (0.2 * np.sin(2.0 * np.pi * 200.0 * t) + 0.02 * rng.normal(size=t.shape)).astype(
        np.float32
    )
    emb = enc.embed(wav_a)
    assert emb.shape == (256,)
    assert np.isclose(float(np.linalg.norm(emb)), 1.0, atol=1e-4)
    embs, mask = enc.enroll_multi_user([wav_a, wav_a], max_speakers=4)
    assert embs.shape == (4, 256)
    assert list(mask) == [1.0, 1.0, 0.0, 0.0]
