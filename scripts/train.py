#!/usr/bin/env python3
"""Unified training entrypoint for VoiceFilter-Lite (CPU / GPU / multi-chip TPU)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from vflite.configs import VFLiteConfig
from vflite.mixer import DynamicMixtureGenerator, load_manifest_jsonl
from vflite.trainer import run_training_loop


def _load_emb_npz(path: Optional[str]) -> Optional[Dict[str, np.ndarray]]:
    if not path:
        return None
    data = np.load(path)
    return {k: data[k] for k in data.files}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a VoiceFilter-Lite model in JAX/Flax.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--embeddings-npz", default=None)
    parser.add_argument("--encoder-name", default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    cfg = VFLiteConfig.load_yaml(args.config)
    if args.batch_size is not None:
        cfg.train.batch_size = int(args.batch_size)

    mdir = Path(args.manifest_dir)
    tier = cfg.data.license_tier
    clean = load_manifest_jsonl(mdir / "clean_train.jsonl", license_tier=tier)
    interferers = (
        load_manifest_jsonl(mdir / "interferers.jsonl", license_tier=tier)
        if (mdir / "interferers.jsonl").is_file()
        else clean
    )
    noises = (
        load_manifest_jsonl(mdir / "noises.jsonl", license_tier=tier)
        if (mdir / "noises.jsonl").is_file()
        else []
    )
    rirs = (
        load_manifest_jsonl(mdir / "rirs.jsonl", license_tier=tier)
        if (mdir / "rirs.jsonl").is_file()
        else []
    )
    embs = _load_emb_npz(args.embeddings_npz)

    gen = DynamicMixtureGenerator(
        cfg,
        clean_targets=clean,
        interferers=interferers,
        noises=noises,
        rirs=rirs,
        embeddings_by_speaker=embs,
        seed=cfg.train.seed,
    )
    res = run_training_loop(
        cfg,
        gen.sample_batch,
        args.output_dir,
        num_steps=args.num_steps,
        encoder_name=args.encoder_name,
        log_every=args.log_every,
    )
    print(json.dumps(res.__dict__, indent=2))


if __name__ == "__main__":
    main()
