#!/usr/bin/env python3
"""Export a trained VoiceFilter-Lite Flax checkpoint to FP32/INT8 ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from vflite.configs import VFLiteConfig
from vflite.export import export_to_onnx
from vflite.models import VoiceFilterLite
from vflite.trainer import load_checkpoint_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VoiceFilter-Lite checkpoint to ONNX.")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--encoder-name", default=None)
    parser.add_argument("--no-int8", action="store_true")
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    cfg = VFLiteConfig.load_yaml(ckpt_dir / "config.yml")
    enc_key = args.encoder_name or cfg.speaker.default_encoder
    emb_dim = int(cfg.speaker.encoder_dims.get(enc_key, cfg.speaker.embedding_dim))
    k_max = cfg.speaker.max_enrolled_speakers if cfg.speaker.multi_user else 1

    mode = cfg.model.output_mode
    if mode == "waveform_crm":
        feat_shape = (1, 8, cfg.audio.freq_bins, 2)
    elif mode == "stft_mag":
        feat_shape = (1, 8, cfg.audio.freq_bins)
    elif mode == "mel128":
        feat_shape = (1, 8, 128)
    else:
        feat_shape = (1, 8, 80)

    model = VoiceFilterLite(cfg=cfg)
    dummy_noisy = np.zeros(feat_shape, dtype=np.float32)
    dummy_spk = np.zeros((1, k_max, emb_dim), dtype=np.float32)
    dummy_mask = np.ones((1, k_max), dtype=np.float32)
    dummy_ref = np.zeros(feat_shape, dtype=np.float32) if cfg.model.enable_aec else None
    template = model.init(
        jax.random.PRNGKey(0),
        dummy_noisy,
        dummy_spk,
        dummy_mask,
        ref_features=dummy_ref,
        encoder_name=enc_key,
        deterministic=True,
    )["params"]

    params, step = load_checkpoint_params(ckpt_dir / "flax_model.msgpack", template, use_ema=True)
    print(f"Loaded EMA checkpoint from step {step}")
    report = export_to_onnx(
        cfg,
        params,
        args.output_dir,
        encoder_name=enc_key,
        export_int8=not args.no_int8,
    )
    print(json.dumps(report.__dict__, indent=2))


if __name__ == "__main__":
    main()
