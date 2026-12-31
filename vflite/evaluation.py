"""Unified evaluation suite: signal quality, downstream ASR WER, and edge RTF.

Metrics supported:
  - Signal quality: SI-SDR, SI-SDRi, Target-Absent Energy Suppression (dB),
    plus optional PESQ and STOI when installed.
  - Downstream ASR WER with Insertion / Deletion / Substitution breakdown
    (critical for VoiceFilter-Lite Asymmetric Loss verification):
      * Whisper (`large-v3-turbo`, 128-Mel)
      * Qwen3-ASR (128-Mel)
      * NVIDIA Nemotron-Speech-Streaming / Parakeet (128-Mel)
      * Sherpa-ONNX Streaming Zipformer (80-fbank)
  - Edge engineering metrics: ONNX file size, CPU Real-Time Factor (RTF),
    algorithmic latency, and streaming-vs-offline max_abs_diff & cosine parity.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def compute_si_sdr(
    estimate: np.ndarray, reference: np.ndarray, eps: float = 1e-8
) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB."""
    est = np.asarray(estimate, dtype=np.float64).reshape(-1)
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    n = min(est.size, ref.size)
    est = est[:n] - np.mean(est[:n])
    ref = ref[:n] - np.mean(ref[:n])

    ref_energy = float(np.sum(ref * ref))
    if ref_energy < eps:
        raise ValueError("Reference signal has near-zero energy; SI-SDR undefined.")
    proj = (float(np.dot(est, ref)) / (ref_energy + eps)) * ref
    noise = est - proj
    ratio = (float(np.sum(proj * proj)) + eps) / (float(np.sum(noise * noise)) + eps)
    return float(10.0 * np.log10(max(ratio, eps)))


def compute_target_absent_suppression_db(
    mixture: np.ndarray, enhanced: np.ndarray, eps: float = 1e-12
) -> float:
    """Energy reduction (dB) when target speaker is absent (higher = better)."""
    mix_e = float(np.mean(np.square(np.asarray(mixture, dtype=np.float64)))) + eps
    enh_e = float(np.mean(np.square(np.asarray(enhanced, dtype=np.float64)))) + eps
    return float(10.0 * np.log10(mix_e / enh_e))


def _normalize_text(text: str) -> List[str]:
    cleaned = re.sub(r"[^\w\s']", " ", text.lower())
    return [tok for tok in cleaned.split() if tok]


@dataclass
class WERStats:
    """Word Error Rate breakdown including S/D/I counts."""

    wer: float
    substitutions: int
    deletions: int
    insertions: int
    ref_words: int


def compute_wer(
    references: Sequence[str], hypotheses: Sequence[str]
) -> WERStats:
    """Exact dynamic-programming WER with Substitutions / Deletions / Insertions."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length")
    total_s = 0
    total_d = 0
    total_i = 0
    total_n = 0

    for ref_str, hyp_str in zip(references, hypotheses):
        ref = _normalize_text(ref_str)
        hyp = _normalize_text(hyp_str)
        n = len(ref)
        m = len(hyp)
        total_n += n
        # dp[i][j] = (total_err, sub, del, ins)
        dp: List[List[Tuple[int, int, int, int]]] = [
            [(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)
        ]
        for i in range(1, n + 1):
            dp[i][0] = (i, 0, i, 0)
        for j in range(1, m + 1):
            dp[0][j] = (j, 0, 0, j)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if ref[i - 1] == hyp[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    sub = (
                        dp[i - 1][j - 1][0] + 1,
                        dp[i - 1][j - 1][1] + 1,
                        dp[i - 1][j - 1][2],
                        dp[i - 1][j - 1][3],
                    )
                    dele = (
                        dp[i - 1][j][0] + 1,
                        dp[i - 1][j][1],
                        dp[i - 1][j][2] + 1,
                        dp[i - 1][j][3],
                    )
                    ins = (
                        dp[i][j - 1][0] + 1,
                        dp[i][j - 1][1],
                        dp[i][j - 1][2],
                        dp[i][j - 1][3] + 1,
                    )
                    dp[i][j] = min(sub, dele, ins, key=lambda x: x[0])
        _, s, d, ins_c = dp[n][m]
        total_s += s
        total_d += d
        total_i += ins_c

    wer = float(total_s + total_d + total_i) / float(max(total_n, 1))
    return WERStats(
        wer=wer,
        substitutions=total_s,
        deletions=total_d,
        insertions=total_i,
        ref_words=total_n,
    )


def benchmark_streaming_rtf(
    runner,
    audio: np.ndarray,
    enrolled_embs: np.ndarray,
    *,
    chunk_frames: int = 4,
    warmup_chunks: int = 3,
) -> Dict[str, float]:
    """Measure real-time factor (RTF) and per-chunk latency on CPU."""
    hop = runner.cfg.audio.hop_length
    sr = runner.cfg.audio.sample_rate
    chunk_samples = chunk_frames * hop
    total_samples = (audio.shape[0] // chunk_samples) * chunk_samples
    audio_trim = np.asarray(audio[:total_samples], dtype=np.float32)

    state = runner.init_stream_state(batch_size=1)
    chunks = [
        audio_trim[i : i + chunk_samples]
        for i in range(0, total_samples, chunk_samples)
    ]
    for c in chunks[:warmup_chunks]:
        _, state = runner.enhance_chunk(c, enrolled_embs, state)

    state = runner.init_stream_state(batch_size=1)
    t0 = time.perf_counter()
    for c in chunks:
        _, state = runner.enhance_chunk(c, enrolled_embs, state)
    elapsed = time.perf_counter() - t0

    audio_sec = float(total_samples) / float(sr)
    chunk_ms = 1000.0 * float(chunk_samples) / float(sr)
    avg_proc_ms = 1000.0 * elapsed / max(len(chunks), 1)
    algo_latency_ms = (
        1000.0 * float(runner.cfg.audio.win_length) / float(sr)
        + (chunk_frames - 1) * 1000.0 * float(hop) / float(sr)
    )
    return {
        "audio_sec": round(audio_sec, 4),
        "wall_sec": round(elapsed, 4),
        "rtf": round(elapsed / max(audio_sec, 1e-6), 5),
        "chunk_ms": round(chunk_ms, 2),
        "avg_chunk_proc_ms": round(avg_proc_ms, 3),
        "algorithmic_latency_ms": round(algo_latency_ms, 2),
    }


class DownstreamASREvaluator:
    """Lazy-loading bridge for the 4 benchmark ASR families.

    Supported backends:
      - `whisper`: Hugging Face / faster-whisper Whisper `large-v3-turbo` (128-Mel)
      - `qwen3_asr`: Hugging Face Qwen3-ASR / Qwen2-Audio (128-Mel)
      - `nemotron`: NVIDIA NeMo Nemotron-Speech-Streaming / Parakeet (128-Mel)
      - `zipformer`: `sherpa-onnx` Streaming Zipformer Transducer (80-fbank)
    """

    def __init__(self, backend: str, model_id: Optional[str] = None) -> None:
        self.backend = backend.lower()
        self.model_id = model_id
        self._engine = None

    def _load(self) -> None:
        if self._engine is not None:
            return
        if self.backend == "whisper":
            try:
                from faster_whisper import WhisperModel

                mid = self.model_id or "large-v3-turbo"
                self._engine = ("faster_whisper", WhisperModel(mid, device="cpu"))
                return
            except ImportError:
                import transformers

                mid = self.model_id or "openai/whisper-large-v3-turbo"
                pipe = transformers.pipeline(
                    "automatic-speech-recognition", model=mid
                )
                self._engine = ("hf_pipeline", pipe)
                return
        if self.backend == "qwen3_asr":
            import transformers

            mid = self.model_id or "Qwen/Qwen3-ASR-1.7B"
            pipe = transformers.pipeline("automatic-speech-recognition", model=mid)
            self._engine = ("hf_pipeline", pipe)
            return
        if self.backend == "nemotron":
            import nemo.collections.asr as nemo_asr

            mid = self.model_id or "nvidia/parakeet-tdt-0.6b-v2"
            model = nemo_asr.models.ASRModel.from_pretrained(mid)
            self._engine = ("nemo", model)
            return
        if self.backend == "zipformer":
            raise NotImplementedError(
                "Pass an initialized sherpa_onnx.OnlineRecognizer via "
                "set_sherpa_recognizer(recognizer) for Zipformer evaluation."
            )
        raise ValueError(f"Unsupported ASR backend: {self.backend!r}")

    def set_sherpa_recognizer(self, recognizer) -> None:
        self._engine = ("sherpa_onnx", recognizer)

    def transcribe(
        self, wav_16k: np.ndarray, sample_rate: int = 16000
    ) -> str:
        self._load()
        kind, engine = self._engine
        x = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        if kind == "faster_whisper":
            segments, _ = engine.transcribe(x, beam_size=1)
            return " ".join(seg.text.strip() for seg in segments).strip()
        if kind == "hf_pipeline":
            res = engine({"array": x, "sampling_rate": sample_rate})
            return str(res.get("text", "")).strip()
        if kind == "nemo":
            import tempfile
            import soundfile as sf

            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                sf.write(tmp.name, x, sample_rate)
                hyps = engine.transcribe([tmp.name])
                if hyps and hasattr(hyps[0], "text"):
                    return str(hyps[0].text).strip()
                return str(hyps[0]).strip() if hyps else ""
        if kind == "sherpa_onnx":
            stream = engine.create_stream()
            stream.accept_waveform(sample_rate, x)
            tail_paddings = np.zeros(int(0.4 * sample_rate), dtype=np.float32)
            stream.accept_waveform(sample_rate, tail_paddings)
            stream.input_finished()
            while engine.is_ready(stream):
                engine.decode_stream(stream)
            return str(engine.get_result(stream)).strip()
        raise RuntimeError(f"Unknown engine kind: {kind!r}")
