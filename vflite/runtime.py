"""Zero-JAX, zero-PyTorch ONNX Runtime streaming & offline inference engine.

Allows deploying exported VoiceFilter-Lite `.onnx` models anywhere Python +
ONNX Runtime runs, with built-in bridges to:
  - Waveform audio output (Mode 1: `waveform_crm` or Mode 2 + noisy phase)
  - Whisper 80/128-Mel & Qwen3-ASR 128-Mel features
  - NVIDIA NeMo / Parakeet / Nemotron-Streaming 128-Mel features
  - Kaldi / Sherpa-ONNX Streaming Zipformer 80-dim fbank features
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from vflite.audio_frontend import (
    CausalSTFT,
    StreamingSTFTState,
    compress_complex_spec,
    convert_stft_mag_for_asr,
    decompress_complex_spec,
)
from vflite.configs import VFLiteConfig
from vflite.speakers import SpeakerEncoder, l2_normalize, load_audio_16k


@dataclass(frozen=True)
class PretrainedVFLiteSpec:
    """Registry metadata for a pretrained VoiceFilter-Lite checkpoint on HF Hub."""

    model_id: str
    hf_repo_id: str
    onnx_fp32_filename: str
    onnx_int8_filename: str
    config_filename: str
    output_mode: str
    causal: bool
    enable_aec: bool
    speaker_encoder: str
    license_tier: str
    description: str


DEFAULT_HF_REPO_ID = "wq2012/voicefilter-lite"


def _spec(
    model_id: str,
    *,
    output_mode: str,
    causal: bool,
    enable_aec: bool = False,
    speaker_encoder: str = "flaxspeaker_base",
    license_tier: str = "permissive",
    description: str = "",
) -> PretrainedVFLiteSpec:
    return PretrainedVFLiteSpec(
        model_id=model_id,
        hf_repo_id=DEFAULT_HF_REPO_ID,
        onnx_fp32_filename=f"models/{model_id}/model_fp32.onnx",
        onnx_int8_filename=f"models/{model_id}/model_int8.onnx",
        config_filename=f"models/{model_id}/config.yml",
        output_mode=output_mode,
        causal=causal,
        enable_aec=enable_aec,
        speaker_encoder=speaker_encoder,
        license_tier=license_tier,
        description=description,
    )


PRETRAINED_VFLITE_MODELS: Dict[str, PretrainedVFLiteSpec] = {
    "v1_conformer_wav_causal_perm": _spec(
        "v1_conformer_wav_causal_perm",
        output_mode="waveform_crm",
        causal=True,
        description=(
            "Flagship V1 causal 2D TF-UNet + Conditional Conformer (CRM, permissive)."
        ),
    ),
    "v1_conformer_wav_noncausal_perm": _spec(
        "v1_conformer_wav_noncausal_perm",
        output_mode="waveform_crm",
        causal=False,
        description=(
            "Flagship V1 non-causal 2D TF-UNet + Conditional Conformer (CRM, permissive)."
        ),
    ),
    "v1_conformer_wav_causal_full": _spec(
        "v1_conformer_wav_causal_full",
        output_mode="waveform_crm",
        causal=True,
        license_tier="full_research",
        description="Flagship V1 causal CRM trained on full multi-corpus research data.",
    ),
    "v1_conformer_mag_causal_perm": _spec(
        "v1_conformer_mag_causal_perm",
        output_mode="stft_mag",
        causal=True,
        description="V1 causal universal zero-iSTFT STFT-magnitude frontend (permissive).",
    ),
    "v1_conformer_mag_noncausal_perm": _spec(
        "v1_conformer_mag_noncausal_perm",
        output_mode="stft_mag",
        causal=False,
        description="V1 non-causal universal zero-iSTFT STFT-magnitude frontend (permissive).",
    ),
    "v1_conformer_mel128_noncausal_perm": _spec(
        "v1_conformer_mel128_noncausal_perm",
        output_mode="mel128",
        causal=False,
        description="V1 non-causal native 128-Mel frontend for Whisper / Qwen3-ASR (permissive).",
    ),
    "v1_lstm_mag_causal_perm": _spec(
        "v1_lstm_mag_causal_perm",
        output_mode="stft_mag",
        causal=True,
        description="Lightweight V1 causal LSTM universal STFT-magnitude frontend (permissive).",
    ),
    "v2_joint_aec_wav_causal_full": _spec(
        "v2_joint_aec_wav_causal_full",
        output_mode="waveform_crm",
        causal=True,
        enable_aec=True,
        license_tier="full_research",
        description="V2 causal Joint AEC + SE + TSE Conditional Conformer (full research).",
    ),
    "v1_scheme_b_adapter_wespeaker_resnet34": _spec(
        "v1_scheme_b_adapter_wespeaker_resnet34",
        output_mode="waveform_crm",
        causal=True,
        speaker_encoder="wespeaker_resnet34",
        description="V1 causal CRM with Scheme B frozen backbone + WeSpeaker ResNet34-LM adapter.",
    ),
    "v1_scheme_b_adapter_wespeaker_campplus": _spec(
        "v1_scheme_b_adapter_wespeaker_campplus",
        output_mode="waveform_crm",
        causal=True,
        speaker_encoder="wespeaker_campplus",
        description=(
            "V1 causal CRM with Scheme B frozen backbone + WeSpeaker CAM++-LM adapter."
        ),
    ),
    "v1_scheme_b_adapter_wespeaker_ecapa1024": _spec(
        "v1_scheme_b_adapter_wespeaker_ecapa1024",
        output_mode="waveform_crm",
        causal=True,
        speaker_encoder="wespeaker_ecapa1024",
        description=(
            "V1 causal CRM with Scheme B frozen backbone + WeSpeaker ECAPA-TDNN-1024 adapter."
        ),
    ),
    "v1_scheme_a_flax_causal_perm": _spec(
        "v1_scheme_a_flax_causal_perm",
        output_mode="waveform_crm",
        causal=True,
        speaker_encoder="flaxspeaker_base",
        description="Scheme A direct-conditioning ablation baseline (FlaxSpeaker Base).",
    ),
    "v1_scheme_a_wespeaker_causal_perm": _spec(
        "v1_scheme_a_wespeaker_causal_perm",
        output_mode="waveform_crm",
        causal=True,
        speaker_encoder="wespeaker_resnet34",
        description="Scheme A standalone ablation baseline (WeSpeaker ResNet34-LM).",
    ),
}


@dataclass
class StreamingRuntimeState:
    """Combined DSP (STFT/iSTFT) + Neural Network cache state for real-time audio."""

    stft_state: StreamingSTFTState
    ref_stft_state: Optional[StreamingSTFTState]
    nn_state: Dict[str, np.ndarray]


class ONNXVoiceFilterLite:
    """Zero-JAX production inference engine for exported VoiceFilter-Lite models."""

    def __init__(
        self,
        onnx_path: Union[str, Path],
        cfg: Union[VFLiteConfig, str, Path],
        *,
        speaker_encoder: Optional[SpeakerEncoder] = None,
        providers: Optional[Sequence[str]] = None,
        intra_op_num_threads: int = 2,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = str(onnx_path)
        self.cfg = (
            cfg
            if isinstance(cfg, VFLiteConfig)
            else VFLiteConfig.load_yaml(cfg)
        )
        self.speaker_encoder = speaker_encoder
        self.stft = CausalSTFT(
            n_fft=self.cfg.audio.n_fft,
            win_length=self.cfg.audio.win_length,
            hop_length=self.cfg.audio.hop_length,
            window=self.cfg.audio.window,
        )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = int(intra_op_num_threads)
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            self.onnx_path,
            sess_options=sess_opts,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        self.input_specs = {i.name: i for i in self.session.get_inputs()}
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.state_input_names = sorted(
            name for name in self.input_specs if name.startswith("state_in_")
        )
        self.state_output_names = sorted(
            name for name in self.output_names if name.startswith("state_out_")
        )
        self.is_stateful = len(self.state_input_names) > 0

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "v1_conformer_wav_causal_perm",
        *,
        quantized: bool = False,
        speaker_encoder: Optional[SpeakerEncoder] = None,
        auto_load_speaker_encoder: bool = False,
        local_model_dir: Optional[Union[str, Path]] = None,
        providers: Optional[Sequence[str]] = None,
        intra_op_num_threads: int = 2,
    ) -> "ONNXVoiceFilterLite":
        """Load a pretrained ONNX VoiceFilter-Lite checkpoint from HF Hub or local dir."""
        if model_id not in PRETRAINED_VFLITE_MODELS:
            raise ValueError(
                f"Unknown model_id={model_id!r}; available: "
                f"{sorted(PRETRAINED_VFLITE_MODELS)}"
            )
        spec = PRETRAINED_VFLITE_MODELS[model_id]
        onnx_rel = spec.onnx_int8_filename if quantized else spec.onnx_fp32_filename
        if local_model_dir is not None:
            base = Path(local_model_dir)
            onnx_file = base / onnx_rel
            cfg_file = base / spec.config_filename
            if not onnx_file.is_file():
                # Also allow pointing directly at a single model directory
                alt_name = "model_int8.onnx" if quantized else "model_fp32.onnx"
                onnx_file = base / alt_name
                cfg_file = base / "config.yml"
            onnx_path = str(onnx_file)
            cfg_path = str(cfg_file)
        else:
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(repo_id=spec.hf_repo_id, filename=onnx_rel)
            cfg_path = hf_hub_download(
                repo_id=spec.hf_repo_id, filename=spec.config_filename
            )

        if speaker_encoder is None and auto_load_speaker_encoder:
            from vflite.speakers import ONNXSpeakerEncoder

            speaker_encoder = ONNXSpeakerEncoder.from_pretrained(
                spec.speaker_encoder, providers=providers
            )
        return cls(
            onnx_path,
            cfg_path,
            speaker_encoder=speaker_encoder,
            providers=providers,
            intra_op_num_threads=intra_op_num_threads,
        )

    def init_stream_state(self, batch_size: int = 1) -> StreamingRuntimeState:
        """Allocate fresh zero-initialized DSP + ONNX streaming state."""
        nn_state: Dict[str, np.ndarray] = {}
        for name in self.state_input_names:
            spec = self.input_specs[name]
            shape = [
                batch_size if (d is None or isinstance(d, str)) else int(d)
                for d in spec.shape
            ]
            dtype = np.int32 if "int32" in spec.type else np.float32
            nn_state[name] = np.zeros(tuple(shape), dtype=dtype)
        ref_state = self.stft.init_state() if self.cfg.model.enable_aec else None
        return StreamingRuntimeState(
            stft_state=self.stft.init_state(),
            ref_stft_state=ref_state,
            nn_state=nn_state,
        )

    def _prepare_speaker_inputs(
        self,
        enrolled: Union[
            np.ndarray,
            Tuple[np.ndarray, np.ndarray],
            Sequence[Union[str, Path, np.ndarray]],
        ],
    ) -> Tuple[np.ndarray, np.ndarray]:
        k_max = (
            self.cfg.speaker.max_enrolled_speakers
            if self.cfg.speaker.multi_user
            else 1
        )
        if isinstance(enrolled, tuple) and len(enrolled) == 2:
            embs, mask = enrolled
            embs_arr = np.asarray(embs, dtype=np.float32)
            mask_arr = np.asarray(mask, dtype=np.float32)
        elif isinstance(enrolled, np.ndarray):
            arr = np.asarray(enrolled, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            embs_arr = l2_normalize(arr)
            mask_arr = np.ones((embs_arr.shape[0],), dtype=np.float32)
        else:
            if self.speaker_encoder is None:
                raise ValueError(
                    "Raw audio enrollment requires `speaker_encoder` to be set."
                )
            embs_arr, mask_arr = self.speaker_encoder.enroll_multi_user(
                enrolled, max_speakers=k_max
            )

        if embs_arr.shape[0] < k_max:
            pad_k = k_max - embs_arr.shape[0]
            embs_arr = np.concatenate(
                [embs_arr, np.zeros((pad_k, embs_arr.shape[1]), dtype=np.float32)],
                axis=0,
            )
            mask_arr = np.concatenate(
                [mask_arr, np.zeros((pad_k,), dtype=np.float32)], axis=0
            )
        return embs_arr[None, :k_max, :], mask_arr[None, :k_max]

    def _spec_to_model_input(self, spec: np.ndarray) -> np.ndarray:
        acfg = self.cfg.audio
        mode = self.cfg.model.output_mode
        if mode == "waveform_crm":
            return compress_complex_spec(spec, power=acfg.power_compression, eps=acfg.eps)
        if mode == "stft_mag":
            return np.power(
                np.maximum(np.abs(spec), acfg.eps), acfg.power_compression
            ).astype(np.float32)
        if mode in ("mel128", "mel80"):
            return convert_stft_mag_for_asr(
                np.abs(spec),
                acfg.mel_variant,
                n_fft=acfg.n_fft,
                sample_rate=acfg.sample_rate,
            )
        raise ValueError(f"Unsupported output_mode={mode!r}")

    def _run_nn(
        self,
        noisy_feat: np.ndarray,
        spk_embs: np.ndarray,
        spk_mask: np.ndarray,
        ref_feat: Optional[np.ndarray],
        nn_state: Optional[Dict[str, np.ndarray]],
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        feeds: Dict[str, np.ndarray] = {
            "noisy_features": noisy_feat[None, ...].astype(np.float32),
            "speaker_embs": spk_embs.astype(np.float32),
            "speaker_mask": spk_mask.astype(np.float32),
        }
        if "ref_features" in self.input_specs:
            if ref_feat is None:
                feeds["ref_features"] = np.zeros_like(feeds["noisy_features"])
            else:
                feeds["ref_features"] = ref_feat[None, ...].astype(np.float32)
        if self.is_stateful:
            if nn_state is None:
                nn_state = self.init_stream_state(batch_size=1).nn_state
            feeds.update(nn_state)

        raw_out = self.session.run(self.output_names, feeds)
        out_map = dict(zip(self.output_names, raw_out))
        enhanced = np.asarray(out_map["enhanced"], dtype=np.float32)[0]
        next_nn_state: Dict[str, np.ndarray] = {}
        for in_name, out_name in zip(self.state_input_names, self.state_output_names):
            next_nn_state[in_name] = out_map[out_name]
        return enhanced, next_nn_state

    def enhance_chunk(
        self,
        audio_chunk: np.ndarray,
        enrolled: Any,
        state: StreamingRuntimeState,
        *,
        ref_chunk: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, np.ndarray], StreamingRuntimeState]:
        """Process one causal streaming chunk (length = multiple of hop_length)."""
        spk_embs, spk_mask = self._prepare_speaker_inputs(enrolled)
        noisy_spec, next_stft = self.stft.analyze_chunk(audio_chunk, state.stft_state)

        next_ref_stft = state.ref_stft_state
        ref_feat: Optional[np.ndarray] = None
        if self.cfg.model.enable_aec:
            if next_ref_stft is None:
                next_ref_stft = self.stft.init_state()
            r_wav = (
                np.zeros_like(audio_chunk, dtype=np.float32)
                if ref_chunk is None
                else np.asarray(ref_chunk, dtype=np.float32)
            )
            ref_spec, next_ref_stft = self.stft.analyze_chunk(r_wav, next_ref_stft)
            ref_feat = self._spec_to_model_input(ref_spec)

        noisy_feat = self._spec_to_model_input(noisy_spec)
        enhanced_feat, next_nn = self._run_nn(
            noisy_feat, spk_embs, spk_mask, ref_feat, state.nn_state
        )

        result: Dict[str, np.ndarray] = {"enhanced_features": enhanced_feat}
        acfg = self.cfg.audio
        mode = self.cfg.model.output_mode
        if mode == "waveform_crm":
            enh_spec = decompress_complex_spec(
                enhanced_feat, power=acfg.power_compression, eps=acfg.eps
            )
            wav_chunk, next_stft = self.stft.synthesize_frames(enh_spec, next_stft)
            result["waveform"] = wav_chunk
            result["stft_mag"] = np.abs(enh_spec).astype(np.float32)
        elif mode == "stft_mag":
            lin_mag = np.power(
                np.maximum(enhanced_feat, acfg.eps), 1.0 / acfg.power_compression
            ).astype(np.float32)
            result["stft_mag"] = lin_mag
            # Optional audible preview via noisy phase + causal OLA
            noisy_phase = noisy_spec / np.maximum(np.abs(noisy_spec), acfg.eps)
            enh_spec = (lin_mag * noisy_phase).astype(np.complex64)
            wav_chunk, next_stft = self.stft.synthesize_frames(enh_spec, next_stft)
            result["waveform"] = wav_chunk

        next_state = StreamingRuntimeState(
            stft_state=next_stft,
            ref_stft_state=next_ref_stft,
            nn_state=next_nn,
        )
        return result, next_state

    def enhance(
        self,
        audio_or_path: Union[str, Path, np.ndarray],
        enrolled: Any,
        *,
        ref_audio: Optional[Union[str, Path, np.ndarray]] = None,
        asr_targets: Optional[Sequence[str]] = None,
    ) -> Dict[str, np.ndarray]:
        """Enhance a complete utterance and optionally return target ASR features."""
        wav = load_audio_16k(audio_or_path, sample_rate=self.cfg.audio.sample_rate)
        orig_len = wav.shape[0]
        spk_embs, spk_mask = self._prepare_speaker_inputs(enrolled)

        noisy_spec = self.stft.stft(wav)
        noisy_feat = self._spec_to_model_input(noisy_spec)

        ref_feat: Optional[np.ndarray] = None
        if self.cfg.model.enable_aec:
            if ref_audio is not None:
                r_wav = load_audio_16k(ref_audio, sample_rate=self.cfg.audio.sample_rate)
                if r_wav.shape[0] < orig_len:
                    r_wav = np.pad(r_wav, (0, orig_len - r_wav.shape[0]))
                else:
                    r_wav = r_wav[:orig_len]
                ref_feat = self._spec_to_model_input(self.stft.stft(r_wav))
            else:
                ref_feat = np.zeros_like(noisy_feat)

        init_nn = self.init_stream_state(batch_size=1).nn_state if self.is_stateful else None
        enhanced_feat, _ = self._run_nn(noisy_feat, spk_embs, spk_mask, ref_feat, init_nn)

        out: Dict[str, np.ndarray] = {"enhanced_features": enhanced_feat}
        acfg = self.cfg.audio
        mode = self.cfg.model.output_mode
        lin_mag: Optional[np.ndarray] = None

        if mode == "waveform_crm":
            enh_spec = decompress_complex_spec(
                enhanced_feat, power=acfg.power_compression, eps=acfg.eps
            )
            out["waveform"] = self.stft.istft(enh_spec, length=orig_len)
            lin_mag = np.abs(enh_spec).astype(np.float32)
            out["stft_mag"] = lin_mag
        elif mode == "stft_mag":
            lin_mag = np.power(
                np.maximum(enhanced_feat, acfg.eps), 1.0 / acfg.power_compression
            ).astype(np.float32)
            out["stft_mag"] = lin_mag
            noisy_phase = noisy_spec / np.maximum(np.abs(noisy_spec), acfg.eps)
            out["waveform"] = self.stft.istft(
                (lin_mag * noisy_phase).astype(np.complex64), length=orig_len
            )

        if asr_targets:
            for target in asr_targets:
                if lin_mag is not None:
                    out[f"asr_{target}"] = convert_stft_mag_for_asr(
                        lin_mag,
                        target,
                        n_fft=acfg.n_fft,
                        sample_rate=acfg.sample_rate,
                    )
                else:
                    # Native mel128 / mel80 mode returns features directly
                    out[f"asr_{target}"] = enhanced_feat
        return out
