#!/usr/bin/env python3
"""End-to-end signal + 4-ASR downstream evaluation suite for VoiceFilter-Lite.

Evaluates `oracle_clean`, `unprocessed`, or any exported `vflite` ONNX model
across all 9 held-out conditions (clean, 1-interferer 0/5 dB, noise 5 dB,
multi-user K=2/4/6, target-absent, and V2 AEC 0 dB) using:
  - Signal metrics: SI-SDR, SI-SDRi, STOI, Target-Absent Suppression (dB), RTF
  - Streaming ASR 1: sherpa-onnx Streaming Zipformer (80-dim fbank)
  - Streaming ASR 2: NVIDIA Nemotron-Speech-Streaming 0.6B (128-Mel, 160 ms)
  - Offline ASR 3:   Whisper large-v3-turbo (128-Mel, waveform or zero-iSTFT direct)
  - Offline ASR 4:   Qwen3-ASR-0.6B (128-Mel, waveform or zero-iSTFT direct)

All metrics are computed strictly from real executed inference outputs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

from vflite.configs import VFLiteConfig
from vflite.evaluation import (
    compute_si_sdr,
    compute_target_absent_suppression_db,
)
from vflite.runtime import ONNXVoiceFilterLite
from vflite.speakers import ONNXSpeakerEncoder, load_audio_16k


_PUNCT_RE = re.compile(r"[^a-z0-9'\s]+")
_SPACE_RE = re.compile(r"\s+")


def normalize_asr_text(text: str) -> str:
    """Standard LibriSpeech-compatible ASR text normalizer."""
    if "<asr_text>" in text:
        text = text.split("<asr_text>", 1)[1]
    t = text.lower().strip()
    t = t.replace("-", " ")
    t = _PUNCT_RE.sub(" ", t)
    t = _SPACE_RE.sub(" ", t).strip()
    return t


def _levenshtein_counts(ref_words: List[str], hyp_words: List[str]) -> Tuple[int, int, int]:
    """Return (substitutions, deletions, insertions) via exact DP backtrace."""
    n, m = len(ref_words), len(hyp_words)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    op = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0=eq, 1=sub, 2=del, 3=ins
    for i in range(1, n + 1):
        dp[i, 0] = i
        op[i, 0] = 2
    for j in range(1, m + 1):
        dp[0, j] = j
        op[0, j] = 3
    for i in range(1, n + 1):
        rw = ref_words[i - 1]
        for j in range(1, m + 1):
            if rw == hyp_words[j - 1]:
                dp[i, j] = dp[i - 1, j - 1]
                op[i, j] = 0
            else:
                sub = dp[i - 1, j - 1] + 1
                dele = dp[i - 1, j] + 1
                ins = dp[i, j - 1] + 1
                best = min(sub, dele, ins)
                dp[i, j] = best
                if best == sub:
                    op[i, j] = 1
                elif best == dele:
                    op[i, j] = 2
                else:
                    op[i, j] = 3
    s = d = ins_c = 0
    i, j = n, m
    while i > 0 or j > 0:
        code = int(op[i, j])
        if code == 0:
            i -= 1
            j -= 1
        elif code == 1:
            s += 1
            i -= 1
            j -= 1
        elif code == 2:
            d += 1
            i -= 1
        else:
            ins_c += 1
            j -= 1
    return s, d, ins_c


def summarize_asr_predictions(
    items: Sequence[Dict[str, Any]], hyps: Dict[str, str]
) -> Dict[str, Any]:
    """Compute per-condition and macro/overall WER + target-absent false alarms."""
    by_cond: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"S": 0, "D": 0, "I": 0, "N": 0, "fa_words": 0, "non_empty": 0, "count": 0}
    )
    tot_s = tot_d = tot_i = tot_n = 0

    for it in items:
        cid = it["id"]
        cond = it["condition"]
        present = bool(it["target_present"])
        hyp_norm = normalize_asr_text(hyps.get(cid, ""))
        hyp_words = hyp_norm.split() if hyp_norm else []
        st = by_cond[cond]
        st["count"] += 1
        if present:
            ref_norm = normalize_asr_text(it["transcript"])
            ref_words = ref_norm.split() if ref_norm else []
            s, d, ins_c = _levenshtein_counts(ref_words, hyp_words)
            st["S"] += s
            st["D"] += d
            st["I"] += ins_c
            st["N"] += len(ref_words)
            tot_s += s
            tot_d += d
            tot_i += ins_c
            tot_n += len(ref_words)
        else:
            st["fa_words"] += len(hyp_words)
            if hyp_words:
                st["non_empty"] += 1

    cond_summary: Dict[str, Any] = {}
    for cond, st in sorted(by_cond.items()):
        if st["N"] > 0:
            wer = (st["S"] + st["D"] + st["I"]) / st["N"]
            cond_summary[cond] = {
                "wer_pct": round(100.0 * wer, 2),
                "S": st["S"],
                "D": st["D"],
                "I": st["I"],
                "N": st["N"],
                "count": st["count"],
            }
        else:
            cond_summary[cond] = {
                "fa_words_mean": round(st["fa_words"] / max(st["count"], 1), 3),
                "fa_words_total": st["fa_words"],
                "non_empty_pct": round(100.0 * st["non_empty"] / max(st["count"], 1), 2),
                "count": st["count"],
            }

    overall_wer = (tot_s + tot_d + tot_i) / max(tot_n, 1)
    # Also compute noisy target-present average (excluding clean_target and target_absent).
    noisy_s = noisy_d = noisy_i = noisy_n = 0
    for cond, st in by_cond.items():
        if cond not in ("clean_target", "target_absent") and st["N"] > 0:
            noisy_s += st["S"]
            noisy_d += st["D"]
            noisy_i += st["I"]
            noisy_n += st["N"]
    noisy_wer = (noisy_s + noisy_d + noisy_i) / max(noisy_n, 1)

    return {
        "overall_wer_pct": round(100.0 * overall_wer, 2),
        "noisy_target_present_wer_pct": round(100.0 * noisy_wer, 2),
        "total_S": tot_s,
        "total_D": tot_d,
        "total_I": tot_i,
        "total_N": tot_n,
        "by_condition": cond_summary,
    }


def _find_onnx(directory: str, substr: str, exclude: Optional[str] = None) -> str:
    for fname in sorted(os.listdir(directory)):
        if substr in fname and fname.endswith(".onnx") and (not exclude or exclude not in fname):
            return os.path.join(directory, fname)
    for fname in sorted(os.listdir(directory)):
        if substr in fname and (not exclude or exclude not in fname):
            return os.path.join(directory, fname)
    raise FileNotFoundError(f"Could not find {substr!r} in {directory}")


def _sherpa_worker(args_tuple: Tuple[str, str, List[Tuple[str, str]], int]) -> Dict[str, str]:
    asr_kind, model_dir, clip_list, num_threads = args_tuple
    import sherpa_onnx

    tokens = os.path.join(model_dir, "tokens.txt")
    if asr_kind == "zipformer":
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=tokens,
            encoder=_find_onnx(model_dir, "encoder", "int8"),
            decoder=_find_onnx(model_dir, "decoder", "int8"),
            joiner=_find_onnx(model_dir, "joiner", "int8"),
            num_threads=num_threads,
            sample_rate=16000,
            feature_dim=80,
        )
    elif asr_kind == "nemotron":
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=tokens,
            encoder=_find_onnx(model_dir, "encoder"),
            decoder=_find_onnx(model_dir, "decoder"),
            joiner=_find_onnx(model_dir, "joiner"),
            num_threads=num_threads,
            sample_rate=16000,
            feature_dim=128,
            model_type="nemo_transducer",
        )
    else:
        raise ValueError(asr_kind)

    tail_pad = np.zeros((int(0.5 * 16000),), dtype=np.float32)
    out: Dict[str, str] = {}
    for cid, wav_path in clip_list:
        wav, _ = sf.read(wav_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        s = rec.create_stream()
        s.accept_waveform(16000, wav)
        s.accept_waveform(16000, tail_pad)
        s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        out[cid] = rec.get_result(s).strip()
    return out


def _whisper_worker(
    args_tuple: Tuple[str, List[Tuple[str, str, Optional[str]]], int]
) -> Dict[str, str]:
    model_id, clip_list, num_threads = args_tuple
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    torch.set_num_threads(num_threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    proc = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    mod = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, dtype=dtype, local_files_only=True
    ).to(device)
    mod.eval()
    if getattr(mod, "generation_config", None) is not None:
        mod.generation_config.max_length = None
    out: Dict[str, str] = {}
    with torch.inference_mode():
        for cid, wav_path, mel_path in clip_list:
            if mel_path is not None:
                # Direct zero-iSTFT 128-Mel feature tensor `(T, 128)` -> `(1, 128, 3000)`
                mel = np.load(mel_path).astype(np.float32).T  # (128, T)
                T = min(mel.shape[1], 3000)
                pad_val = float(mel.min()) if mel.size > 0 else -1.0
                feat = np.full((1, 128, 3000), pad_val, dtype=np.float32)
                feat[0, :, :T] = mel[:, :T]
                inp_t = torch.from_numpy(feat).to(device=device, dtype=dtype)
            else:
                wav, _ = sf.read(wav_path, dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=-1)
                inp_t = proc(wav, sampling_rate=16000, return_tensors="pt")[
                    "input_features"
                ].to(device=device, dtype=dtype)
            ids = mod.generate(inp_t, language="en", task="transcribe", max_new_tokens=96)
            out[cid] = proc.batch_decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0].strip()
    return out


def _qwen3_worker(
    args_tuple: Tuple[str, List[Tuple[str, str, Optional[str]]], int]
) -> Dict[str, str]:
    model_id, clip_list, num_threads = args_tuple
    import torch
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

    torch.set_num_threads(num_threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    proc = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    mod = Qwen3ASRForConditionalGeneration.from_pretrained(
        model_id, dtype=dtype, local_files_only=True
    ).to(device)
    mod.eval()
    out: Dict[str, str] = {}
    with torch.inference_mode():
        for cid, wav_path, mel_path in clip_list:
            wav, _ = sf.read(wav_path, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            msgs = [{"role": "user", "content": [{"type": "audio", "audio": wav}]}]
            q_inp = proc.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            if mel_path is not None:
                # Replace input_features directly with zero-iSTFT enhanced 128-Mel!
                mel = np.load(mel_path).astype(np.float32).T  # (128, T_enh)
                target_t = int(q_inp["input_features"].shape[-1])
                pad_val = float(mel.min()) if mel.size > 0 else -1.0
                aligned = np.full((1, 128, target_t), pad_val, dtype=np.float32)
                t_copy = min(mel.shape[1], target_t)
                aligned[0, :, :t_copy] = mel[:, :t_copy]
                q_inp["input_features"] = torch.from_numpy(aligned)
            q_inp = {
                k: (
                    v.to(device=device, dtype=dtype)
                    if v.is_floating_point()
                    else v.to(device=device)
                )
                for k, v in q_inp.items()
            }
            q_ids = mod.generate(**q_inp, max_new_tokens=96)
            gen = q_ids[:, q_inp["input_ids"].shape[1] :]
            out[cid] = proc.batch_decode(gen, skip_special_tokens=True)[0].strip()
    return out


def _shard_list(lst: List[Any], n: int) -> List[List[Any]]:
    return [lst[i::n] for i in range(n) if lst[i::n]]


def run_parallel_asr(
    asr_name: str,
    clip_specs: List[Tuple[str, str, Optional[str]]],
    *,
    zipformer_dir: str,
    nemotron_dir: str,
    whisper_model: str,
    qwen3_model: str,
    workers: int,
    threads_per_worker: int,
) -> Dict[str, str]:
    shards = _shard_list(clip_specs, max(1, workers))
    merged: Dict[str, str] = {}
    if asr_name in ("zipformer", "nemotron"):
        mdir = zipformer_dir if asr_name == "zipformer" else nemotron_dir
        tasks = [
            (asr_name, mdir, [(cid, wp) for cid, wp, _ in sh], threads_per_worker)
            for sh in shards
        ]
        with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            for part in pool.map(_sherpa_worker, tasks):
                merged.update(part)
    elif asr_name == "whisper":
        tasks = [(whisper_model, sh, threads_per_worker) for sh in shards]
        with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            for part in pool.map(_whisper_worker, tasks):
                merged.update(part)
    elif asr_name == "qwen3":
        tasks = [(qwen3_model, sh, threads_per_worker) for sh in shards]
        with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            for part in pool.map(_qwen3_worker, tasks):
                merged.update(part)
    else:
        raise ValueError(f"Unknown ASR: {asr_name}")
    return merged


def enhance_suite_with_onnx(
    items: Sequence[Dict[str, Any]],
    *,
    onnx_path: str,
    config_path: str,
    speaker_encoder_name: str,
    work_dir: Path,
    use_feature_direct_for_offline: bool = False,
) -> Tuple[List[Tuple[str, str, Optional[str]]], Dict[str, Any]]:
    """Run exported ONNX VoiceFilter-Lite on all clips; compute signal & RTF metrics."""
    from pystoi import stoi as compute_stoi

    cfg = VFLiteConfig.load_yaml(config_path)
    enhancer = ONNXVoiceFilterLite(onnx_path, cfg, intra_op_num_threads=1)
    spk_enc = ONNXSpeakerEncoder.from_pretrained(speaker_encoder_name)

    emb_cache: Dict[str, np.ndarray] = {}

    def _get_emb(path: str) -> np.ndarray:
        if path not in emb_cache:
            emb_cache[path] = spk_enc.embed(path)
        return emb_cache[path]

    work_dir.mkdir(parents=True, exist_ok=True)
    clip_specs: List[Tuple[str, str, Optional[str]]] = []

    si_sdr_raw_by_c: Dict[str, List[float]] = defaultdict(list)
    si_sdr_enh_by_c: Dict[str, List[float]] = defaultdict(list)
    stoi_raw_by_c: Dict[str, List[float]] = defaultdict(list)
    stoi_enh_by_c: Dict[str, List[float]] = defaultdict(list)
    absent_supp_list: List[float] = []
    total_audio_sec = 0.0
    total_infer_sec = 0.0

    for it in items:
        cid = it["id"]
        cond = it["condition"]
        mix_wav = load_audio_16k(it["mix_path"], sample_rate=16000)
        tgt_wav = load_audio_16k(it["target_path"], sample_rate=16000)
        ref_wav = (
            load_audio_16k(it["ref_path"], sample_rate=16000)
            if (cfg.model.enable_aec and it.get("ref_path"))
            else None
        )
        embs = np.stack([_get_emb(p) for p in it["enrolled_paths"]], axis=0)
        targets = ["whisper_128"] if (
            use_feature_direct_for_offline and cfg.model.output_mode in ("stft_mag", "mel128")
        ) else None

        t0 = time.monotonic()
        res = enhancer.enhance(mix_wav, embs, ref_audio=ref_wav, asr_targets=targets)
        dt = time.monotonic() - t0
        total_infer_sec += dt
        total_audio_sec += len(mix_wav) / 16000.0

        enh_wav = res.get("waveform")
        mel_path: Optional[str] = None
        wav_out = work_dir / f"{cid}_enh.wav"

        if cfg.model.output_mode == "waveform_crm":
            assert enh_wav is not None
            sf.write(wav_out, enh_wav, 16000)
        elif cfg.model.output_mode == "stft_mag":
            assert enh_wav is not None
            sf.write(wav_out, enh_wav, 16000)
            if use_feature_direct_for_offline and "asr_whisper_128" in res:
                mp = work_dir / f"{cid}_mel128.npy"
                np.save(mp, res["asr_whisper_128"].astype(np.float32))
                mel_path = str(mp)
        elif cfg.model.output_mode == "mel128":
            mp = work_dir / f"{cid}_mel128.npy"
            np.save(mp, res["enhanced_features"].astype(np.float32))
            mel_path = str(mp)
            wav_out = Path(it["mix_path"])
        else:
            raise ValueError(cfg.model.output_mode)

        clip_specs.append((cid, str(wav_out), mel_path))

        if enh_wav is not None:
            if it["target_present"]:
                si_sdr_raw_by_c[cond].append(compute_si_sdr(mix_wav, tgt_wav))
                si_sdr_enh_by_c[cond].append(compute_si_sdr(enh_wav, tgt_wav))
                try:
                    stoi_raw_by_c[cond].append(float(compute_stoi(tgt_wav, mix_wav, 16000)))
                    stoi_enh_by_c[cond].append(float(compute_stoi(tgt_wav, enh_wav, 16000)))
                except Exception:
                    pass
            else:
                absent_supp_list.append(
                    compute_target_absent_suppression_db(mix_wav, enh_wav)
                )

    sig_by_cond: Dict[str, Any] = {}
    all_raw, all_enh = [], []
    all_sraw, all_senh = [], []
    for cond in sorted(si_sdr_enh_by_c.keys()):
        r_m = float(np.mean(si_sdr_raw_by_c[cond]))
        e_m = float(np.mean(si_sdr_enh_by_c[cond]))
        rec: Dict[str, Any] = {
            "si_sdr_raw_db": round(r_m, 3),
            "si_sdr_enh_db": round(e_m, 3),
            "si_sdri_db": round(e_m - r_m, 3),
        }
        if stoi_enh_by_c[cond]:
            sr_m = float(np.mean(stoi_raw_by_c[cond]))
            se_m = float(np.mean(stoi_enh_by_c[cond]))
            rec["stoi_raw"] = round(sr_m, 4)
            rec["stoi_enh"] = round(se_m, 4)
            rec["stoi_delta"] = round(se_m - sr_m, 4)
            if cond != "clean_target":
                all_sraw.extend(stoi_raw_by_c[cond])
                all_senh.extend(stoi_enh_by_c[cond])
        sig_by_cond[cond] = rec
        if cond != "clean_target":
            all_raw.extend(si_sdr_raw_by_c[cond])
            all_enh.extend(si_sdr_enh_by_c[cond])

    signal_summary: Dict[str, Any] = {
        "cpu_rtf_1thread": round(total_infer_sec / max(total_audio_sec, 1e-6), 5),
        "noisy_si_sdr_raw_db": round(float(np.mean(all_raw)), 3) if all_raw else None,
        "noisy_si_sdr_enh_db": round(float(np.mean(all_enh)), 3) if all_enh else None,
        "noisy_si_sdri_db": (
            round(float(np.mean(all_enh) - np.mean(all_raw)), 3)
            if all_raw and all_enh
            else None
        ),
        "noisy_stoi_raw": round(float(np.mean(all_sraw)), 4) if all_sraw else None,
        "noisy_stoi_enh": round(float(np.mean(all_senh)), 4) if all_senh else None,
        "target_absent_suppression_db": (
            round(float(np.mean(absent_supp_list)), 3) if absent_supp_list else None
        ),
        "by_condition": sig_by_cond,
    }
    return clip_specs, signal_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark VoiceFilter-Lite across 4 ASRs.")
    parser.add_argument("--eval-json", required=True)
    parser.add_argument(
        "--mode", choices=["oracle_clean", "unprocessed", "vflite_onnx"], required=True
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--onnx-path", default=None)
    parser.add_argument("--config-path", default=None)
    parser.add_argument("--speaker-encoder", default="flaxspeaker_base")
    parser.add_argument("--feature-direct", action="store_true")
    parser.add_argument("--work-dir", default="/tmp/vflite_eval_work")
    parser.add_argument("--asrs", default="zipformer,nemotron,whisper,qwen3")
    parser.add_argument("--zipformer-dir", default="/tmp/vflite_asr_models/zipformer_en")
    parser.add_argument("--nemotron-dir", default="/tmp/vflite_asr_models/nemotron_160ms_int8")
    parser.add_argument("--whisper-model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--qwen3-model", default="Qwen/Qwen3-ASR-0.6B-hf")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    args = parser.parse_args()

    items = json.load(open(args.eval_json, "r", encoding="utf-8"))
    t_start = time.monotonic()

    signal_summary: Optional[Dict[str, Any]] = None
    if args.mode == "oracle_clean":
        clip_specs = [(it["id"], it["target_path"], None) for it in items]
    elif args.mode == "unprocessed":
        from pystoi import stoi as compute_stoi

        clip_specs = [(it["id"], it["mix_path"], None) for it in items]
        si_sdr_by_c: Dict[str, List[float]] = defaultdict(list)
        stoi_by_c: Dict[str, List[float]] = defaultdict(list)
        for it in items:
            if it["target_present"]:
                m = load_audio_16k(it["mix_path"])
                t = load_audio_16k(it["target_path"])
                si_sdr_by_c[it["condition"]].append(compute_si_sdr(m, t))
                try:
                    stoi_by_c[it["condition"]].append(float(compute_stoi(t, m, 16000)))
                except Exception:
                    pass
        noisy_sdr = [v for c, vs in si_sdr_by_c.items() if c != "clean_target" for v in vs]
        noisy_stoi = [v for c, vs in stoi_by_c.items() if c != "clean_target" for v in vs]
        signal_summary = {
            "noisy_si_sdr_raw_db": round(float(np.mean(noisy_sdr)), 3) if noisy_sdr else None,
            "noisy_stoi_raw": round(float(np.mean(noisy_stoi)), 4) if noisy_stoi else None,
            "by_condition": {
                c: {
                    "si_sdr_raw_db": round(float(np.mean(si_sdr_by_c[c])), 3),
                    "stoi_raw": round(float(np.mean(stoi_by_c[c])), 4) if stoi_by_c[c] else None,
                }
                for c in sorted(si_sdr_by_c.keys())
            },
        }
    else:
        assert args.onnx_path and args.config_path
        clip_specs, signal_summary = enhance_suite_with_onnx(
            items,
            onnx_path=args.onnx_path,
            config_path=args.config_path,
            speaker_encoder_name=args.speaker_encoder,
            work_dir=Path(args.work_dir) / args.label,
            use_feature_direct_for_offline=args.feature_direct,
        )

    asr_list = [a.strip() for a in args.asrs.split(",") if a.strip()]
    asr_results: Dict[str, Any] = {}
    for asr_name in asr_list:
        t0 = time.monotonic()
        hyps = run_parallel_asr(
            asr_name,
            clip_specs,
            zipformer_dir=args.zipformer_dir,
            nemotron_dir=args.nemotron_dir,
            whisper_model=args.whisper_model,
            qwen3_model=args.qwen3_model,
            workers=args.workers,
            threads_per_worker=args.threads_per_worker,
        )
        summary = summarize_asr_predictions(items, hyps)
        summary["elapsed_sec"] = round(time.monotonic() - t0, 2)
        asr_results[asr_name] = summary
        fa_val = summary["by_condition"].get("target_absent", {}).get("fa_words_mean", 0)
        print(
            f"[{args.label}] {asr_name:10s} | overall WER={summary['overall_wer_pct']:5.2f}% | "
            f"noisy WER={summary['noisy_target_present_wer_pct']:5.2f}% | "
            f"absent FA={fa_val:.2f} w/utt ({summary['elapsed_sec']}s)",
            flush=True,
        )

    payload = {
        "label": args.label,
        "mode": args.mode,
        "onnx_path": args.onnx_path,
        "config_path": args.config_path,
        "speaker_encoder": args.speaker_encoder if args.mode == "vflite_onnx" else None,
        "feature_direct": bool(args.feature_direct),
        "eval_json": args.eval_json,
        "num_clips": len(items),
        "wall_time_sec": round(time.monotonic() - t_start, 2),
        "signal": signal_summary,
        "asr": asr_results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved verified benchmark results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
