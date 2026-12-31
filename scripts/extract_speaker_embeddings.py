#!/usr/bin/env python3
"""Pre-extract speaker embeddings from FlaxSpeaker / WeSpeaker ONNX models."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from vflite.mixer import load_manifest_jsonl
from vflite.speakers import ONNXSpeakerEncoder


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-extract per-speaker embeddings into a compact .npz cache."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--encoder", default="flaxspeaker_base")
    parser.add_argument("--encoder-dir", default=None)
    parser.add_argument("--max-utts-per-speaker", type=int, default=8)
    args = parser.parse_args()

    entries = load_manifest_jsonl(args.manifest, license_tier="full_research")
    by_spk: Dict[str, List[str]] = defaultdict(list)
    for item in entries:
        if len(by_spk[item.speaker_id]) < args.max_utts_per_speaker:
            by_spk[item.speaker_id].append(item.audio_path)

    encoder = ONNXSpeakerEncoder.from_pretrained(
        args.encoder, local_model_dir=args.encoder_dir
    )
    emb_dict: Dict[str, np.ndarray] = {}
    for idx, (spk, paths) in enumerate(sorted(by_spk.items()), start=1):
        vecs = [encoder.embed(p) for p in paths]
        emb_dict[spk] = np.stack(vecs, axis=0).astype(np.float32)
        if idx % 100 == 0 or idx == len(by_spk):
            print(f"Extracted {idx}/{len(by_spk)} speakers ({args.encoder})")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **emb_dict)
    print(f"Saved {len(emb_dict)} speaker embedding pools -> {out}")


if __name__ == "__main__":
    main()
