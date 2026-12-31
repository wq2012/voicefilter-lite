#!/usr/bin/env python3
"""Build deterministic held-out evaluation mixtures with ground-truth transcripts.

Generates fixed `.wav` test pairs and a JSON metadata index across all core
evaluation conditions (clean target, 1-interferer, noise-only, multi-user K=1..6,
target-absent, and V2 AEC far-end echo) so every model checkpoint and downstream
ASR (Whisper, Qwen3-ASR, Nemotron-Streaming, sherpa-onnx Zipformer) is benchmarked
on the exact same audio clips.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

from vflite.mixer import (
    _apply_rir,
    _fit_length,
    _rms,
    _scale_to_snr,
    _simulate_aec_echo,
    _synthetic_rir,
    load_manifest_jsonl,
)
from vflite.speakers import load_audio_16k


def _load_librispeech_transcripts(split_dir: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for trans in sorted(split_dir.rglob("*.trans.txt")):
        with open(trans, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(" ", 1)
                if len(parts) == 2:
                    mapping[parts[0]] = parts[1]
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic ASR/TSE eval suite.")
    parser.add_argument("--librispeech-test-dir", required=True)
    parser.add_argument("--noises-manifest", default=None)
    parser.add_argument("--rirs-manifest", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-per-condition", type=int, default=40)
    parser.add_argument("--min-sec", type=float, default=2.5)
    parser.add_argument("--max-sec", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    sr = 16000
    test_root = Path(args.librispeech_test_dir)
    transcripts = _load_librispeech_transcripts(test_root)

    by_spk: Dict[str, List[Tuple[Path, str]]] = defaultdict(list)
    by_spk_enroll: Dict[str, List[Path]] = defaultdict(list)
    for flac in sorted(test_root.rglob("*.flac")):
        utt_id = flac.stem
        if utt_id in transcripts:
            spk = f"ls_{flac.parts[-3]}"
            dur = float(sf.info(str(flac)).duration)
            by_spk_enroll[spk].append(flac)
            if args.min_sec <= dur <= args.max_sec:
                by_spk[spk].append((flac, transcripts[utt_id]))
    speakers = sorted(
        s for s, items in by_spk.items() if len(items) >= 2 and len(by_spk_enroll[s]) >= 3
    )
    if len(speakers) < 8:
        raise RuntimeError(f"Expected >= 8 speakers in {test_root}, found {len(speakers)}")

    noises = (
        load_manifest_jsonl(args.noises_manifest, license_tier="permissive")
        if args.noises_manifest
        else []
    )
    rirs = (
        load_manifest_jsonl(args.rirs_manifest, license_tier="permissive")
        if args.rirs_manifest
        else []
    )

    out_dir = Path(args.output_dir)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    conditions = [
        "clean_target",
        "interferer_0db",
        "interferer_5db",
        "noise_5db",
        "multi_user_k2",
        "multi_user_k4",
        "multi_user_k6",
        "target_absent",
        "aec_0db",
    ]
    records: List[Dict[str, object]] = []

    for cond in conditions:
        for idx in range(args.num_per_condition):
            tgt_spk = speakers[int(rng.integers(0, len(speakers)))]
            tgt_utts = by_spk[tgt_spk]
            tgt_path, tgt_text = tgt_utts[int(rng.integers(0, len(tgt_utts)))]
            enroll_candidates = [p for p in by_spk_enroll[tgt_spk] if p != tgt_path]
            enroll_path = enroll_candidates[int(rng.integers(0, len(enroll_candidates)))]

            clean = load_audio_16k(tgt_path, sample_rate=sr)
            # Normalize clean target RMS to 0.08 (never crop target speech).
            r_clean = _rms(clean)
            if r_clean > 1e-6:
                clean = (clean * (0.08 / r_clean)).astype(np.float32)

            k_enroll = 1
            if cond == "multi_user_k2":
                k_enroll = 2
            elif cond == "multi_user_k4":
                k_enroll = 4
            elif cond == "multi_user_k6":
                k_enroll = 6

            other_spks = [s for s in speakers if s != tgt_spk]
            distractors = list(rng.choice(other_spks, size=k_enroll - 1, replace=False))
            enrolled_spks = [tgt_spk] + distractors
            rng.shuffle(enrolled_spks)
            enrolled_paths = []
            for s in enrolled_spks:
                if s == tgt_spk:
                    enrolled_paths.append(str(enroll_path.resolve()))
                else:
                    p_d, _ = by_spk[s][int(rng.integers(0, len(by_spk[s])))]
                    enrolled_paths.append(str(p_d.resolve()))

            non_enrolled = [s for s in speakers if s not in set(enrolled_spks)]
            inter_spk = non_enrolled[int(rng.integers(0, len(non_enrolled)))]
            inter_path, _ = by_spk[inter_spk][int(rng.integers(0, len(by_spk[inter_spk])))]
            inter_wav = _fit_length(
                load_audio_16k(inter_path, sample_rate=sr), clean.size, rng, allow_repeat=True
            )

            rir = (
                load_audio_16k(
                    rirs[int(rng.integers(0, len(rirs)))].audio_path, sample_rate=sr
                )
                if rirs
                else _synthetic_rir(rng, sr=sr)
            )
            noise_wav = (
                _fit_length(
                    load_audio_16k(
                        noises[int(rng.integers(0, len(noises)))].audio_path, sample_rate=sr
                    ),
                    clean.size,
                    rng,
                    allow_repeat=True,
                )
                if noises
                else rng.normal(0.0, 0.03, size=clean.shape).astype(np.float32)
            )

            ref_wav = None
            target_present = True
            if cond == "clean_target":
                mix = clean.copy()
                target = clean.copy()
            elif cond in ("interferer_0db", "multi_user_k2", "multi_user_k4", "multi_user_k6"):
                mix = clean + _scale_to_snr(clean, inter_wav, 0.0)
                target = clean.copy()
            elif cond == "interferer_5db":
                mix = clean + _scale_to_snr(clean, inter_wav, 5.0)
                target = clean.copy()
            elif cond == "noise_5db":
                mix = clean + _scale_to_snr(clean, noise_wav, 5.0)
                target = clean.copy()
            elif cond == "target_absent":
                mix = inter_wav.copy()
                target = np.zeros_like(mix)
                target_present = False
                tgt_text = ""
            elif cond == "aec_0db":
                echo = _simulate_aec_echo(inter_wav, rir, rng, sr=sr)
                mix = clean + _scale_to_snr(clean, echo, 0.0)
                target = clean.copy()
                ref_wav = inter_wav.copy()
            else:
                raise ValueError(cond)

            peak = max(float(np.max(np.abs(mix))), float(np.max(np.abs(target))), 1e-6)
            if peak > 0.95:
                sc = 0.95 / peak
                mix = (mix * sc).astype(np.float32)
                target = (target * sc).astype(np.float32)
                if ref_wav is not None:
                    ref_wav = (ref_wav * sc).astype(np.float32)

            stem = f"{cond}_{idx:03d}"
            mix_p = wav_dir / f"{stem}_mix.wav"
            tgt_p = wav_dir / f"{stem}_target.wav"
            sf.write(mix_p, mix, sr)
            sf.write(tgt_p, target, sr)
            ref_p = None
            if ref_wav is not None:
                ref_p = wav_dir / f"{stem}_ref.wav"
                sf.write(ref_p, ref_wav, sr)

            records.append(
                {
                    "id": stem,
                    "condition": cond,
                    "target_present": target_present,
                    "target_speaker": tgt_spk,
                    "enrolled_speakers": enrolled_spks,
                    "enrolled_paths": enrolled_paths,
                    "mix_path": str(mix_p.resolve()),
                    "target_path": str(tgt_p.resolve()),
                    "ref_path": str(ref_p.resolve()) if ref_p is not None else None,
                    "transcript": tgt_text,
                }
            )

    _ = _apply_rir
    index_path = out_dir / "eval_suite.json"
    index_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Generated {len(records)} fixed evaluation mixtures -> {index_path}")


if __name__ == "__main__":
    main()
