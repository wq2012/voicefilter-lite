#!/usr/bin/env python3
"""Evaluate a VoiceFilter-Lite checkpoint/ONNX model across signal, multi-user, and ASR suites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from vflite.audio_frontend import CausalSTFT, decompress_complex_spec
from vflite.configs import VFLiteConfig
from vflite.evaluation import (
    DownstreamASREvaluator,
    benchmark_streaming_rtf,
    compute_si_sdr,
    compute_target_absent_suppression_db,
    compute_wer,
)
from vflite.mixer import DynamicMixtureGenerator, load_manifest_jsonl
from vflite.runtime import ONNXVoiceFilterLite


def _load_emb_npz(path: Optional[str]) -> Optional[Dict[str, np.ndarray]]:
    if not path:
        return None
    data = np.load(path)
    return {k: data[k] for k in data.files}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate exported VoiceFilter-Lite ONNX model.")
    parser.add_argument("--model-onnx", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--embeddings-npz", default=None)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--asr-backend",
        default=None,
        choices=["whisper", "qwen3_asr", "nemotron"],
        help="Optional downstream ASR backend for WER evaluation.",
    )
    parser.add_argument("--asr-model-id", default=None)
    args = parser.parse_args()

    cfg = VFLiteConfig.load_yaml(args.config)
    runner = ONNXVoiceFilterLite(args.model_onnx, cfg)

    mdir = Path(args.manifest_dir)
    test_clean = load_manifest_jsonl(mdir / "clean_test.jsonl", license_tier=cfg.data.license_tier)
    noises = (
        load_manifest_jsonl(mdir / "noises.jsonl", license_tier=cfg.data.license_tier)
        if (mdir / "noises.jsonl").is_file()
        else []
    )
    rirs = (
        load_manifest_jsonl(mdir / "rirs.jsonl", license_tier=cfg.data.license_tier)
        if (mdir / "rirs.jsonl").is_file()
        else []
    )
    embs = _load_emb_npz(args.embeddings_npz)

    gen = DynamicMixtureGenerator(
        cfg,
        clean_targets=test_clean,
        noises=noises,
        rirs=rirs,
        embeddings_by_speaker=embs,
        seed=args.seed,
    )

    si_sdr_raw: List[float] = []
    si_sdr_enh: List[float] = []
    si_sdri: List[float] = []
    absent_supp_db: List[float] = []

    asr = (
        DownstreamASREvaluator(args.asr_backend, model_id=args.asr_model_id)
        if args.asr_backend
        else None
    )
    asr_refs: List[str] = []
    asr_hyps_raw: List[str] = []
    asr_hyps_enh: List[str] = []

    sample_audio_for_rtf = None
    sample_embs_for_rtf = None

    for _ in range(args.num_samples):
        ex = gen.sample_example()
        noisy_wav = ex["noisy_wav"]
        target_wav = ex["target_wav"]
        enrolled = (ex["speaker_embs"], ex["speaker_mask"])
        present = float(ex["target_present"]) > 0.5

        if sample_audio_for_rtf is None:
            sample_audio_for_rtf = noisy_wav
            sample_embs_for_rtf = enrolled

        res = runner.enhance(noisy_wav, enrolled)
        enh_wav = res.get("waveform")
        if enh_wav is None:
            continue

        if present:
            raw_s = compute_si_sdr(noisy_wav, target_wav)
            enh_s = compute_si_sdr(enh_wav, target_wav)
            si_sdr_raw.append(raw_s)
            si_sdr_enh.append(enh_s)
            si_sdri.append(enh_s - raw_s)
            if asr is not None:
                asr_refs.append(asr.transcribe(target_wav, cfg.audio.sample_rate))
                asr_hyps_raw.append(asr.transcribe(noisy_wav, cfg.audio.sample_rate))
                asr_hyps_enh.append(asr.transcribe(enh_wav, cfg.audio.sample_rate))
        else:
            absent_supp_db.append(compute_target_absent_suppression_db(noisy_wav, enh_wav))

    report: Dict[str, object] = {
        "model_onnx": str(args.model_onnx),
        "config": cfg.name,
        "num_samples": args.num_samples,
        "num_target_present": len(si_sdri),
        "num_target_absent": len(absent_supp_db),
        "si_sdr_raw_db": round(float(np.mean(si_sdr_raw)), 4) if si_sdr_raw else None,
        "si_sdr_enhanced_db": round(float(np.mean(si_sdr_enh)), 4) if si_sdr_enh else None,
        "si_sdri_db": round(float(np.mean(si_sdri)), 4) if si_sdri else None,
        "target_absent_suppression_db": (
            round(float(np.mean(absent_supp_db)), 4) if absent_supp_db else None
        ),
    }
    if runner.is_stateful and sample_audio_for_rtf is not None:
        report["streaming_rtf"] = benchmark_streaming_rtf(
            runner, sample_audio_for_rtf, sample_embs_for_rtf
        )
    if asr is not None and asr_refs:
        raw_wer = compute_wer(asr_refs, asr_hyps_raw)
        enh_wer = compute_wer(asr_refs, asr_hyps_enh)
        report["asr_eval"] = {
            "backend": args.asr_backend,
            "raw_wer": raw_wer.__dict__,
            "enhanced_wer": enh_wer.__dict__,
        }

    # Verify unused imports stay clean
    _ = (CausalSTFT, decompress_complex_spec)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
