"""Multi-corpus layered dynamic mixture simulator for VoiceFilter-Lite V1 & V2.

Separates clean training targets from diverse noisy interferer/enrollment pools
so models never learn to retain background music/noise from wild corpora
(such as VoxCeleb / CN-Celeb / Fisher), while still gaining full acoustic and
accent robustness.

Supports:
  - License tier filtering: `permissive` (commercial-clean) vs `full_research`
  - All 6 V1 scenarios: clean_target, 1_interferer, 2_interferers, noise_only,
    interferer_and_noise, target_absent
  - Multi-user enrollment pools (K in [1, max_enrolled_speakers]) with random
    target slot placement
  - V2 Joint AEC far-end echo simulation (delay + RIR + mild nonlinearity)
  - 8 kHz telephone bandwidth simulation and multi-source noise/RIR augmentation
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import signal

from vflite.audio_frontend import (
    CausalSTFT,
    compress_complex_spec,
    convert_stft_mag_for_asr,
)
from vflite.configs import VFLiteConfig
from vflite.speakers import l2_normalize, load_audio_16k

PERMISSIVE_CORPORA = frozenset(
    {
        "librispeech",
        "libritts",
        "mls",
        "vctk",
        "ljspeech",
        "aishell1",
        "aishell3",
        "musan",
        "rirs_noises",
        "wham",
        "dns",
        "fsd50k",
        "spoken_wiki",
        "synthetic",
    }
)


@dataclass
class UtteranceEntry:
    """Single audio entry in a speech/noise/RIR manifest."""

    audio_path: str
    speaker_id: str
    corpus: str
    role: str  # "clean_target" | "interferer" | "noise" | "rir"
    duration_sec: float = 0.0
    license_tier: str = "permissive"  # "permissive" | "full_research"
    embedding_key: Optional[str] = None


def load_manifest_jsonl(
    path: Union[str, Path], *, license_tier: str = "full_research"
) -> List[UtteranceEntry]:
    """Load JSONL manifest filtered by license tier."""
    entries: List[UtteranceEntry] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            tier = raw.get("license_tier")
            if tier is None:
                corpus = str(raw.get("corpus", "")).lower()
                tier = "permissive" if corpus in PERMISSIVE_CORPORA else "full_research"
            if license_tier == "permissive" and tier != "permissive":
                continue
            entries.append(
                UtteranceEntry(
                    audio_path=str(raw["audio_path"]),
                    speaker_id=str(raw.get("speaker_id", "unknown")),
                    corpus=str(raw.get("corpus", "unknown")),
                    role=str(raw.get("role", "clean_target")),
                    duration_sec=float(raw.get("duration_sec", 0.0)),
                    license_tier=tier,
                    embedding_key=raw.get("embedding_key"),
                )
            )
    return entries


def save_manifest_jsonl(
    entries: Sequence[UtteranceEntry], path: Union[str, Path]
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in entries:
            f.write(
                json.dumps(
                    {
                        "audio_path": item.audio_path,
                        "speaker_id": item.speaker_id,
                        "corpus": item.corpus,
                        "role": item.role,
                        "duration_sec": item.duration_sec,
                        "license_tier": item.license_tier,
                        "embedding_key": item.embedding_key,
                    }
                )
                + "\n"
            )


def _rms(wav: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.sqrt(np.mean(np.square(wav), dtype=np.float64) + eps))


def _fit_length(
    wav: np.ndarray, target_len: int, rng: np.random.Generator, allow_repeat: bool = False
) -> np.ndarray:
    """Crop randomly or zero-pad/tile a 1D waveform to exact `target_len`."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return np.zeros((target_len,), dtype=np.float32)
    if x.size == target_len:
        return x.copy()
    if x.size > target_len:
        start = int(rng.integers(0, x.size - target_len + 1))
        return x[start : start + target_len].copy()
    if allow_repeat:
        reps = (target_len + x.size - 1) // x.size
        tiled = np.tile(x, reps)
        start = int(rng.integers(0, tiled.size - target_len + 1))
        return tiled[start : start + target_len].copy()
    out = np.zeros((target_len,), dtype=np.float32)
    max_offset = target_len - x.size
    offset = int(rng.integers(0, max_offset + 1)) if max_offset > 0 else 0
    out[offset : offset + x.size] = x
    return out


def _apply_rir(
    wav: np.ndarray, rir: np.ndarray, early_only_ms: Optional[float] = None, sr: int = 16000
) -> np.ndarray:
    """Convolve signal with normalized RIR preserving direct-path alignment."""
    h = np.asarray(rir, dtype=np.float32).reshape(-1)
    if h.size == 0:
        return wav.copy()
    peak_idx = int(np.argmax(np.abs(h)))
    h = h[peak_idx:]
    if early_only_ms is not None:
        early_samples = max(1, int(round(sr * early_only_ms / 1000.0)))
        h = h[:early_samples]
    h_energy = float(np.sqrt(np.sum(np.square(h), dtype=np.float64) + 1e-12))
    h = h / max(h_energy, 1e-8)
    conv = signal.fftconvolve(wav, h, mode="full")[: wav.shape[0]]
    return conv.astype(np.float32)


def _synthetic_rir(rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    """Fast synthetic exponentially decaying room impulse response fallback."""
    rt60 = float(rng.uniform(0.12, 0.55))
    length = min(int(sr * rt60), sr)
    t = np.arange(length, dtype=np.float32) / float(sr)
    decay = np.exp(-6.9078 * t / max(rt60, 0.05))
    rir = rng.normal(0.0, 1.0, size=(length,)).astype(np.float32) * decay
    rir[0] = 1.0
    return rir


def _simulate_telephone_bw(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Simulate 8 kHz narrowband telephone channel (300–3400 Hz)."""
    if sr <= 8000:
        return wav
    down = signal.resample_poly(wav, 1, 2)
    up = signal.resample_poly(down, 2, 1)[: wav.shape[0]]
    if up.shape[0] < wav.shape[0]:
        up = np.pad(up, (0, wav.shape[0] - up.shape[0]))
    return up.astype(np.float32)


def _scale_to_snr(
    signal_wav: np.ndarray, interferer_wav: np.ndarray, snr_db: float
) -> np.ndarray:
    """Scale `interferer_wav` so SNR(signal / interferer) == `snr_db`."""
    sig_rms = _rms(signal_wav)
    int_rms = _rms(interferer_wav)
    if sig_rms < 1e-6 or int_rms < 1e-6:
        return interferer_wav
    desired_int_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return (interferer_wav * (desired_int_rms / int_rms)).astype(np.float32)


def _simulate_aec_echo(
    far_end: np.ndarray,
    rir: np.ndarray,
    rng: np.random.Generator,
    sr: int = 16000,
) -> np.ndarray:
    """Simulate acoustic echo from far-end playback with delay, RIR & soft clip."""
    # Random acoustic + buffer delay in [0, 80] ms.
    delay_samples = int(rng.integers(0, int(0.08 * sr) + 1))
    delayed = np.zeros_like(far_end)
    if delay_samples < far_end.shape[0]:
        delayed[delay_samples:] = far_end[: far_end.shape[0] - delay_samples]
    # Mild loudspeaker harmonic distortion.
    drive = float(rng.uniform(0.5, 2.0))
    distorted = np.tanh(drive * delayed) / drive
    return _apply_rir(distorted, rir, sr=sr)


def prepare_model_features(
    cfg: VFLiteConfig,
    noisy_wav: np.ndarray,
    target_wav: np.ndarray,
    ref_wav: Optional[np.ndarray] = None,
    stft: Optional[CausalSTFT] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Transform waveforms `(L,)` into model-space `(noisy_feat, target_feat, ref_feat)`."""
    acfg = cfg.audio
    mode = cfg.model.output_mode
    if stft is None:
        stft = CausalSTFT(
            n_fft=acfg.n_fft,
            win_length=acfg.win_length,
            hop_length=acfg.hop_length,
            window=acfg.window,
        )

    noisy_spec = stft.stft(noisy_wav)
    target_spec = stft.stft(target_wav)
    ref_spec = stft.stft(ref_wav) if ref_wav is not None else None

    if mode == "waveform_crm":
        noisy_feat = compress_complex_spec(
            noisy_spec, power=acfg.power_compression, eps=acfg.eps
        )
        target_feat = compress_complex_spec(
            target_spec, power=acfg.power_compression, eps=acfg.eps
        )
        ref_feat = (
            compress_complex_spec(ref_spec, power=acfg.power_compression, eps=acfg.eps)
            if ref_spec is not None
            else None
        )
        return noisy_feat, target_feat, ref_feat

    if mode == "stft_mag":
        p = acfg.power_compression
        noisy_feat = np.power(np.maximum(np.abs(noisy_spec), acfg.eps), p).astype(
            np.float32
        )
        target_feat = np.power(np.maximum(np.abs(target_spec), acfg.eps), p).astype(
            np.float32
        )
        ref_feat = (
            np.power(np.maximum(np.abs(ref_spec), acfg.eps), p).astype(np.float32)
            if ref_spec is not None
            else None
        )
        return noisy_feat, target_feat, ref_feat

    if mode in ("mel128", "mel80"):
        asr_target = acfg.mel_variant
        noisy_feat = convert_stft_mag_for_asr(
            np.abs(noisy_spec), asr_target, n_fft=acfg.n_fft, sample_rate=acfg.sample_rate
        )
        target_feat = convert_stft_mag_for_asr(
            np.abs(target_spec), asr_target, n_fft=acfg.n_fft, sample_rate=acfg.sample_rate
        )
        ref_feat = (
            convert_stft_mag_for_asr(
                np.abs(ref_spec), asr_target, n_fft=acfg.n_fft, sample_rate=acfg.sample_rate
            )
            if ref_spec is not None
            else None
        )
        return noisy_feat, target_feat, ref_feat

    raise ValueError(f"Unsupported output_mode={mode!r}")


class DynamicMixtureGenerator:
    """On-the-fly multi-corpus mixture simulator for VoiceFilter-Lite training."""

    def __init__(
        self,
        cfg: VFLiteConfig,
        clean_targets: Sequence[UtteranceEntry],
        *,
        interferers: Optional[Sequence[UtteranceEntry]] = None,
        noises: Optional[Sequence[UtteranceEntry]] = None,
        rirs: Optional[Sequence[UtteranceEntry]] = None,
        embeddings_by_speaker: Optional[Dict[str, np.ndarray]] = None,
        waveform_loader=None,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.sr = cfg.audio.sample_rate
        self.seg_len = int(round(cfg.data.segment_seconds * self.sr))
        # Ensure seg_len is an exact multiple of hop_length for clean STFT alignment.
        hop = cfg.audio.hop_length
        self.seg_len = ((self.seg_len + hop - 1) // hop) * hop
        self.stft = CausalSTFT(
            n_fft=cfg.audio.n_fft,
            win_length=cfg.audio.win_length,
            hop_length=cfg.audio.hop_length,
            window=cfg.audio.window,
        )
        self.waveform_loader = waveform_loader or (
            lambda path: load_audio_16k(path, sample_rate=self.sr)
        )

        self.clean_targets = list(clean_targets)
        if not self.clean_targets:
            raise ValueError("clean_targets pool cannot be empty")
        self.interferers = list(interferers) if interferers else list(clean_targets)
        self.noises = list(noises) if noises else []
        self.rirs = list(rirs) if rirs else []
        self.embeddings_by_speaker = embeddings_by_speaker or {}

        # Index clean targets by speaker for fast multi-user enrollment sampling.
        self.speaker_to_utts: Dict[str, List[UtteranceEntry]] = {}
        for item in self.clean_targets:
            self.speaker_to_utts.setdefault(item.speaker_id, []).append(item)
        self.all_speakers = sorted(self.speaker_to_utts.keys())
        if len(self.all_speakers) < 2:
            raise ValueError("Need at least 2 distinct speakers in clean_targets")

    def _get_speaker_embedding(self, speaker_id: str) -> np.ndarray:
        if speaker_id in self.embeddings_by_speaker:
            emb = self.embeddings_by_speaker[speaker_id]
            if emb.ndim == 2:
                idx = int(self.rng.integers(0, emb.shape[0]))
                return l2_normalize(emb[idx])
            return l2_normalize(emb)
        # Deterministic fallback unit vector per speaker_id (useful for synthetic tests).
        h = abs(hash(speaker_id)) % (2**32 - 1)
        local_rng = np.random.default_rng(h)
        vec = local_rng.normal(0.0, 1.0, size=(self.cfg.speaker.embedding_dim,))
        return l2_normalize(vec.astype(np.float32))

    def _sample_rir(self) -> np.ndarray:
        if self.rirs:
            entry = self.rirs[int(self.rng.integers(0, len(self.rirs)))]
            return self.waveform_loader(entry.audio_path)
        return _synthetic_rir(self.rng, sr=self.sr)

    def _sample_noise(self) -> np.ndarray:
        if self.noises:
            entry = self.noises[int(self.rng.integers(0, len(self.noises)))]
            wav = self.waveform_loader(entry.audio_path)
            return _fit_length(wav, self.seg_len, self.rng, allow_repeat=True)
        # Synthetic pink-ish colored noise fallback when no noise corpus is attached.
        white = self.rng.normal(0.0, 0.05, size=(self.seg_len,)).astype(np.float32)
        b, a = signal.butter(1, 0.25)
        return signal.lfilter(b, a, white).astype(np.float32)

    def _sample_scenario(self) -> str:
        dcfg = self.cfg.data
        names = [
            "clean_target",
            "one_interferer",
            "two_interferers",
            "noise_only",
            "interferer_and_noise",
            "target_absent",
        ]
        probs = np.array(
            [
                dcfg.clean_target_prob,
                dcfg.one_interferer_prob,
                dcfg.two_interferer_prob,
                dcfg.noise_only_prob,
                dcfg.interferer_and_noise_prob,
                dcfg.target_absent_prob,
            ],
            dtype=np.float64,
        )
        probs = probs / probs.sum()
        return str(self.rng.choice(names, p=probs))

    def sample_example(self) -> Dict[str, np.ndarray]:
        """Generate one complete training example with features & labels."""
        dcfg = self.cfg.data
        scfg = self.cfg.speaker
        scenario = self._sample_scenario()

        # 1. Pick target speaker and clean target utterance
        target_spk = self.all_speakers[int(self.rng.integers(0, len(self.all_speakers)))]
        tgt_pool = self.speaker_to_utts[target_spk]
        tgt_entry = tgt_pool[int(self.rng.integers(0, len(tgt_pool)))]
        clean_wav = _fit_length(
            self.waveform_loader(tgt_entry.audio_path), self.seg_len, self.rng
        )
        # Normalize target RMS to a realistic speech range
        tgt_rms = _rms(clean_wav)
        if tgt_rms > 1e-6:
            desired_rms = float(self.rng.uniform(0.04, 0.16))
            clean_wav = clean_wav * (desired_rms / tgt_rms)

        # 2. Build enrolled speaker pool (K in [1, max_enrolled_speakers])
        k_max = scfg.max_enrolled_speakers if scfg.multi_user else 1
        k_active = int(self.rng.integers(1, k_max + 1)) if scfg.multi_user else 1
        other_speakers = [s for s in self.all_speakers if s != target_spk]
        distractor_k = min(k_active - 1, len(other_speakers))
        distractors = (
            list(self.rng.choice(other_speakers, size=distractor_k, replace=False))
            if distractor_k > 0
            else []
        )
        enrolled_ids = [target_spk] + distractors
        self.rng.shuffle(enrolled_ids)
        enrolled_set = set(enrolled_ids)

        emb_dim = self._get_speaker_embedding(target_spk).shape[0]
        enrolled_embs = np.zeros((k_max, emb_dim), dtype=np.float32)
        enrolled_mask = np.zeros((k_max,), dtype=np.float32)
        for i, sid in enumerate(enrolled_ids):
            enrolled_embs[i] = self._get_speaker_embedding(sid)
            enrolled_mask[i] = 1.0

        # 3. Compose mixture per scenario
        use_rir = bool(self.rng.random() < dcfg.rir_prob)
        target_rir = self._sample_rir() if use_rir else None
        if target_rir is not None:
            # Target keeps dry/early reflections (dereverberation friendly)
            target_ref = _apply_rir(clean_wav, target_rir, early_only_ms=50.0, sr=self.sr)
            mix_target = _apply_rir(clean_wav, target_rir, sr=self.sr)
        else:
            target_ref = clean_wav.copy()
            mix_target = clean_wav.copy()

        def _sample_interferer_wav() -> np.ndarray:
            for _ in range(16):
                cand = self.interferers[int(self.rng.integers(0, len(self.interferers)))]
                if cand.speaker_id not in enrolled_set:
                    wav = _fit_length(
                        self.waveform_loader(cand.audio_path), self.seg_len, self.rng
                    )
                    if use_rir:
                        wav = _apply_rir(wav, self._sample_rir(), sr=self.sr)
                    return wav
            # Fallback if tiny synthetic dataset has only 2 speakers
            cand = self.interferers[int(self.rng.integers(0, len(self.interferers)))]
            return _fit_length(
                self.waveform_loader(cand.audio_path), self.seg_len, self.rng
            )

        target_present = 1.0
        has_speech_interferer = 0.0
        if scenario == "clean_target":
            noisy_wav = mix_target.copy()
        elif scenario == "one_interferer":
            inter1 = _sample_interferer_wav()
            sir = float(self.rng.uniform(*dcfg.sir_db_range))
            noisy_wav = mix_target + _scale_to_snr(mix_target, inter1, sir)
            has_speech_interferer = 1.0
        elif scenario == "two_interferers":
            inter1 = _sample_interferer_wav()
            inter2 = _sample_interferer_wav()
            sir1 = float(self.rng.uniform(*dcfg.sir_db_range))
            sir2 = float(self.rng.uniform(*dcfg.sir_db_range))
            noisy_wav = (
                mix_target
                + _scale_to_snr(mix_target, inter1, sir1)
                + _scale_to_snr(mix_target, inter2, sir2)
            )
            has_speech_interferer = 1.0
        elif scenario == "noise_only":
            noise = self._sample_noise()
            snr = float(self.rng.uniform(*dcfg.snr_db_range))
            noisy_wav = mix_target + _scale_to_snr(mix_target, noise, snr)
            has_speech_interferer = 0.0
        elif scenario == "interferer_and_noise":
            inter1 = _sample_interferer_wav()
            noise = self._sample_noise()
            sir = float(self.rng.uniform(*dcfg.sir_db_range))
            snr = float(self.rng.uniform(*dcfg.snr_db_range))
            noisy_wav = (
                mix_target
                + _scale_to_snr(mix_target, inter1, sir)
                + _scale_to_snr(mix_target, noise, snr)
            )
            has_speech_interferer = 1.0
        elif scenario == "target_absent":
            inter1 = _sample_interferer_wav()
            noise = self._sample_noise()
            snr = float(self.rng.uniform(*dcfg.snr_db_range))
            noisy_wav = inter1 + _scale_to_snr(inter1, noise, snr)
            target_ref = np.zeros_like(noisy_wav)
            target_present = 0.0
            has_speech_interferer = 1.0
        else:
            raise ValueError(f"Unknown scenario={scenario!r}")

        # 4. Optional V2 Joint AEC far-end echo mixing
        ref_wav: Optional[np.ndarray] = None
        if self.cfg.model.enable_aec:
            if self.rng.random() < dcfg.aec_prob:
                far_end = _sample_interferer_wav()
                echo = _simulate_aec_echo(far_end, self._sample_rir(), self.rng, sr=self.sr)
                ser = float(self.rng.uniform(*dcfg.ser_db_range))
                ref_scale_src = mix_target if target_present > 0.5 else noisy_wav
                scaled_echo = _scale_to_snr(ref_scale_src, echo, ser)
                noisy_wav = noisy_wav + scaled_echo
                ref_wav = far_end.astype(np.float32)
            else:
                ref_wav = np.zeros_like(noisy_wav)

        # 5. Optional 8 kHz telephone channel augmentation
        if self.rng.random() < dcfg.telephone_bw_prob:
            noisy_wav = _simulate_telephone_bw(noisy_wav, sr=self.sr)
            if target_present > 0.5:
                target_ref = _simulate_telephone_bw(target_ref, sr=self.sr)

        # Prevent clipping while keeping exact relative scale between mixture and target
        peak = max(float(np.max(np.abs(noisy_wav))), float(np.max(np.abs(target_ref))), 1e-6)
        if peak > 0.95:
            scale = 0.95 / peak
            noisy_wav = (noisy_wav * scale).astype(np.float32)
            target_ref = (target_ref * scale).astype(np.float32)
            if ref_wav is not None:
                ref_wav = (ref_wav * scale).astype(np.float32)

        noisy_feat, target_feat, ref_feat = prepare_model_features(
            self.cfg, noisy_wav, target_ref, ref_wav=ref_wav, stft=self.stft
        )

        target_slot = (
            0 if target_present < 0.5 else (1 + enrolled_ids.index(target_spk))
        )
        out: Dict[str, np.ndarray] = {
            "noisy_features": noisy_feat,
            "target_features": target_feat,
            "speaker_embs": enrolled_embs,
            "speaker_mask": enrolled_mask,
            "target_present": np.float32(target_present),
            "target_slot": np.int32(target_slot),
            "has_speech_interferer": np.float32(has_speech_interferer),
            "noisy_wav": noisy_wav,
            "target_wav": target_ref,
        }
        if ref_feat is not None:
            out["ref_features"] = ref_feat
        return out

    def sample_batch(self, batch_size: int) -> Dict[str, np.ndarray]:
        """Collate `batch_size` examples into stacked NumPy arrays."""
        items = [self.sample_example() for _ in range(batch_size)]
        keys = items[0].keys()
        return {k: np.stack([it[k] for it in items], axis=0) for k in keys}


class ShardedAudioPool:
    """In-memory int16 audio pool backed by `.npz` shards (zero I/O during training)."""

    def __init__(
        self,
        shard_paths: Sequence[Union[str, Path]],
        *,
        role: str = "clean_target",
        license_tier: str = "full_research",
    ) -> None:
        self.entries: List[UtteranceEntry] = []
        self._arrays: List[np.ndarray] = []
        self._offsets: List[np.ndarray] = []
        self._lookup: Dict[str, Tuple[int, int]] = {}

        for shard_idx, sp in enumerate(shard_paths):
            data = np.load(sp, allow_pickle=False)
            audio = data["audio_int16"]
            offsets = data["offsets"]
            spks = data["speaker_ids"]
            corpora = data["corpora"]
            tiers = data["license_tiers"]
            self._arrays.append(audio)
            self._offsets.append(offsets)

            for i in range(len(spks)):
                tier = str(tiers[i])
                if license_tier == "permissive" and tier != "permissive":
                    continue
                key = f"{role}://{shard_idx}/{i}"
                dur = float(offsets[i + 1] - offsets[i]) / 16000.0
                self._lookup[key] = (shard_idx, i)
                self.entries.append(
                    UtteranceEntry(
                        audio_path=key,
                        speaker_id=str(spks[i]),
                        corpus=str(corpora[i]),
                        role=role,
                        duration_sec=round(dur, 3),
                        license_tier=tier,
                    )
                )

    def load_waveform(self, key: str) -> np.ndarray:
        shard_idx, item_idx = self._lookup[key]
        offsets = self._offsets[shard_idx]
        start = int(offsets[item_idx])
        end = int(offsets[item_idx + 1])
        pcm16 = self._arrays[shard_idx][start:end]
        return (pcm16.astype(np.float32) / 32768.0)


def make_sharded_waveform_loader(*pools: ShardedAudioPool):
    """Build a unified RAM-speed waveform loader across multiple `ShardedAudioPool`s."""
    pool_map: Dict[str, ShardedAudioPool] = {}
    for pool in pools:
        for key in pool._lookup:
            pool_map[key] = pool

    def _loader(key: str) -> np.ndarray:
        return pool_map[key].load_waveform(key)

    return _loader
