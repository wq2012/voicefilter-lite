#!/usr/bin/env python3
"""Pack layered audio manifests into fast int16 `.npz` shards for high-throughput training.

At 16 kHz int16, 100 hours of speech occupies ~11.5 GB, enabling entire
multi-corpus pools (clean targets, interferers, noises, RIRs) to fit in host
RAM for zero-I/O-bottleneck dynamic on-the-fly mixture simulation on GPU/TPU.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from vflite.mixer import UtteranceEntry, load_manifest_jsonl
from vflite.speakers import load_audio_16k


def _load_one(
    entry: UtteranceEntry, sample_rate: int, max_samples: int
) -> Optional[Tuple[np.ndarray, UtteranceEntry]]:
    try:
        wav = load_audio_16k(entry.audio_path, sample_rate=sample_rate)
        if wav.size < sample_rate // 10:
            return None
        if max_samples > 0 and wav.size > max_samples:
            wav = wav[:max_samples]
        pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16)
        return pcm16, entry
    except Exception:
        return None


def pack_manifest_to_shards(
    entries: List[UtteranceEntry],
    output_dir: Path,
    prefix: str,
    *,
    sample_rate: int = 16000,
    max_duration_sec: float = 12.0,
    utts_per_shard: int = 4000,
    max_workers: int = 16,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    max_samples = int(round(max_duration_sec * sample_rate)) if max_duration_sec > 0 else 0
    shard_index = []

    for shard_idx in range(0, len(entries), utts_per_shard):
        chunk = entries[shard_idx : shard_idx + utts_per_shard]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(
                pool.map(lambda e: _load_one(e, sample_rate, max_samples), chunk)
            )
        valid = [r for r in results if r is not None]
        if not valid:
            continue

        offsets = [0]
        audio_parts = []
        speaker_ids = []
        corpora = []
        license_tiers = []
        for pcm16, ent in valid:
            audio_parts.append(pcm16)
            offsets.append(offsets[-1] + int(pcm16.size))
            speaker_ids.append(ent.speaker_id)
            corpora.append(ent.corpus)
            license_tiers.append(ent.license_tier)

        concat_audio = np.concatenate(audio_parts, axis=0)
        shard_id = shard_idx // utts_per_shard
        shard_name = f"{prefix}_shard_{shard_id:04d}.npz"
        shard_path = output_dir / shard_name
        np.savez(
            shard_path,
            audio_int16=concat_audio,
            offsets=np.asarray(offsets, dtype=np.int64),
            speaker_ids=np.asarray(speaker_ids),
            corpora=np.asarray(corpora),
            license_tiers=np.asarray(license_tiers),
        )
        hours = float(concat_audio.size) / float(sample_rate) / 3600.0
        shard_index.append(
            {
                "shard": shard_name,
                "num_utterances": len(valid),
                "hours": round(hours, 3),
            }
        )
        print(f"Packed {shard_name}: {len(valid)} utts ({hours:.2f} h)")

    index_path = output_dir / f"{prefix}_index.json"
    index_path.write_text(json.dumps(shard_index, indent=2), encoding="utf-8")
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack JSONL manifest into int16 .npz shards.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--license-tier", default="full_research")
    parser.add_argument("--max-utterances", type=int, default=0)
    parser.add_argument("--max-duration-sec", type=float, default=12.0)
    parser.add_argument("--utts-per-shard", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    entries = load_manifest_jsonl(args.manifest, license_tier=args.license_tier)
    if args.max_utterances > 0 and len(entries) > args.max_utterances:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(entries), size=args.max_utterances, replace=False)
        entries = [entries[int(i)] for i in sorted(idx)]

    pack_manifest_to_shards(
        entries,
        Path(args.output_dir),
        args.prefix,
        max_duration_sec=args.max_duration_sec,
        utts_per_shard=args.utts_per_shard,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
