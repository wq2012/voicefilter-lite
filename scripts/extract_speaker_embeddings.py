#!/usr/bin/env python3
"""Pre-extract speaker embeddings from FlaxSpeaker / WeSpeaker ONNX models."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from vflite.mixer import load_manifest_jsonl
from vflite.speakers import ONNXSpeakerEncoder, load_audio_16k

_WORKER_ENCODER: Optional[ONNXSpeakerEncoder] = None
_WORKER_MAX_SAMPLES: int = 0


def _init_worker(
    encoder_id: str,
    encoder_dir: Optional[str],
    intra_threads: int,
    max_samples: int,
) -> None:
    global _WORKER_ENCODER, _WORKER_MAX_SAMPLES
    _WORKER_MAX_SAMPLES = int(max_samples)
    _WORKER_ENCODER = ONNXSpeakerEncoder.from_pretrained(
        encoder_id, local_model_dir=encoder_dir
    )
    if intra_threads != 2:
        _WORKER_ENCODER = ONNXSpeakerEncoder(
            _WORKER_ENCODER.onnx_path,
            family=_WORKER_ENCODER.family,
            encoder_id=_WORKER_ENCODER.encoder_id,
            intra_op_num_threads=intra_threads,
        )


def _extract_speaker(item: Tuple[str, List[str]]) -> Tuple[str, Optional[np.ndarray]]:
    spk, paths = item
    assert _WORKER_ENCODER is not None
    vecs = []
    for p in paths:
        try:
            wav = load_audio_16k(p, sample_rate=16000)
            if _WORKER_MAX_SAMPLES > 0 and wav.size > _WORKER_MAX_SAMPLES:
                wav = wav[:_WORKER_MAX_SAMPLES]
            vecs.append(_WORKER_ENCODER.embed(wav))
        except Exception:
            continue
    if not vecs:
        return spk, None
    return spk, np.stack(vecs, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-extract per-speaker embeddings into a compact .npz cache."
    )
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--encoder", default="flaxspeaker_base")
    parser.add_argument("--encoder-dir", default=None)
    parser.add_argument("--max-utts-per-speaker", type=int, default=3)
    parser.add_argument("--max-enroll-sec", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--intra-threads", type=int, default=1)
    args = parser.parse_args()

    by_spk: Dict[str, List[str]] = defaultdict(list)
    for mpath in args.manifests:
        entries = load_manifest_jsonl(mpath, license_tier="full_research")
        for item in entries:
            if len(by_spk[item.speaker_id]) < args.max_utts_per_speaker:
                by_spk[item.speaker_id].append(item.audio_path)

    # Ensure model file is cached before spawning workers.
    _ = ONNXSpeakerEncoder.from_pretrained(args.encoder, local_model_dir=args.encoder_dir)
    items = sorted(by_spk.items())
    max_samples = int(round(args.max_enroll_sec * 16000)) if args.max_enroll_sec > 0 else 0
    emb_dict: Dict[str, np.ndarray] = {}

    if args.workers <= 1:
        _init_worker(args.encoder, args.encoder_dir, args.intra_threads, max_samples)
        for idx, item in enumerate(items, start=1):
            spk, arr = _extract_speaker(item)
            if arr is not None:
                emb_dict[spk] = arr
            if idx % 200 == 0 or idx == len(items):
                print(f"Extracted {idx}/{len(items)} speakers ({args.encoder})", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.encoder, args.encoder_dir, args.intra_threads, max_samples),
        ) as pool:
            for idx, (spk, arr) in enumerate(pool.map(_extract_speaker, items), start=1):
                if arr is not None:
                    emb_dict[spk] = arr
                if idx % 200 == 0 or idx == len(items):
                    print(
                        f"Extracted {idx}/{len(items)} speakers ({args.encoder})",
                        flush=True,
                    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **emb_dict)
    print(f"Saved {len(emb_dict)} speaker embedding pools -> {out}")


if __name__ == "__main__":
    main()
