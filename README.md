# `vflite` — Open-Source Streaming & Offline VoiceFilter-Lite for Modern ASR

[![Python application](https://github.com/wq2012/voicefilter-lite/actions/workflows/python-app.yml/badge.svg)](https://github.com/wq2012/voicefilter-lite/actions/workflows/python-app.yml)
[![PyPI](https://img.shields.io/pypi/v/vflite.svg)](https://pypi.org/project/vflite/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-13%20Models-blue)](https://huggingface.co/wq2012/voicefilter-lite)
[![Live Browser Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Browser%20WASM%20Space-0E6B68)](https://huggingface.co/spaces/wq2012/voicefilter-lite)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **This is not an officially supported Google product.**

**`vflite`** (`wq2012/voicefilter-lite`) is an open-source, production-ready **Target Speaker Extraction (TSE)**, **Multi-User Speech Enhancement (V1)**, and **Joint Acoustic Echo Cancellation (V2 Joint-AEC)** framework—built from scratch in **JAX/Flax** on public multi-corpus datasets and exported to **zero-JAX, zero-PyTorch ONNX (FP32 & INT8) and TFLite (INT8)** runtimes for modern streaming and foundation ASR ecosystems.

---

## Highlights

- **Zero-JAX Production Runtime (`pip install vflite`)**: End-user inference depends only on `numpy`, `scipy`, `soundfile`, `pyyaml`, `onnxruntime`, and `huggingface-hub`—no JAX, PyTorch, or TensorFlow required at deployment time.
- **2D TF-UNet + Pre-LN Conditional Conformer & Lightweight LSTM**:
  - Strict zero-lookahead **causal streaming** (`causal=True`, sliding-window ALiBi KV caches + causal 2D/1D conv buffers, mathematically verified `< 1e-4` offline-vs-streaming parity, **`RTF = 0.244–0.445`** on 1 CPU thread).
  - Full-context **non-causal** (`causal=False`) for offline/chunked foundation ASRs.
- **Three Practical Output Modes**:
  1. **`waveform_crm`**: Complex-STFT ratio masking + exact COLA-normalized Overlap-Add iSTFT—works with any downstream ASR or audio pipeline.
  2. **`stft_mag`**: Universal zero-iSTFT enhanced STFT magnitude with deterministic linear projections to **Whisper (80/128-Mel)**, **Qwen3-ASR (128-Mel)**, **NVIDIA NeMo / Nemotron-Streaming (128-Mel)**, and **Kaldi / Sherpa-ONNX Zipformer (80-fbank)** (achieves up to `57.2 dB` target-absent suppression and lowest ASR false alarms).
  3. **`mel128` / `mel80`**: Direct ultra-fast ASR Mel refinement (`RTF = 0.244`, `5.2 MB` INT8).
- **Unified V1 (Single & Multi-User $K \ge 1$) + V2 (Joint AEC + SE + TSE)**:
  - Per-layer contextual cosine multi-user attention + learnable dummy target-absent slot + bounded residual FiLM.
  - V2 Joint-AEC cuts **`0 dB` far-end loudspeaker echo WER by `65.6%–86.1%` relative** across all 4 modern ASRs (`+9.96 dB` SI-SDRi on echo, `RTF = 0.344`).
- **Four Heterogeneous Speaker Encoders on One Frozen Backbone (Zero-Audio Scheme B)**:
  - Native zero-JAX ONNX runners for **[FlaxSpeaker](https://github.com/wq2012/FlaxSpeaker)** (`flaxspeaker_base` 256-D, `8.2 MB` INT8) and **WeSpeaker** (`wespeaker_resnet34` 256-D, `wespeaker_campplus` 512-D, `wespeaker_ecapa1024` 192-D).
  - **Zero-Audio Closed-Form + Validation-Gated Distilled Alignment** (`vflite/adapter_align.py`, `scripts/align_speaker_adapter.py`) adapts the 100%-frozen `7.59M` backbone to any new speaker encoder in **~1 minute on CPU** with **zero audio mixing**, `0.54%–1.08%` adapter parameters, beating end-to-end audio adapter fine-tuning by **`7.92 pp`** mean WER and outperforming 30k-step standalone Scheme A training on 3 of 4 ASRs.
- **Commercial-Clean License Tiers**:
  - **`*_perm` (Permissive / Apache-2.0 friendly)**: Trained strictly on LibriSpeech 960h + MLS (8 langs) + VCTK + MUSAN + OpenSLR-28—matching `full_research` English WER with zero licensing restrictions.
  - **`*_full` (Full Multi-Corpus Research)**: Adds VoxCeleb1 and CN-Celeb1 strictly as interferers and far-end echo sources.

---

## Quick Start (30 Seconds)

### Install

```bash
pip install vflite                  # Zero-JAX ONNX inference runtime
# Optional extras:
pip install "vflite[train]"         # JAX / Flax / Optax training
pip install "vflite[export]"        # ONNX FP32/INT8 & TFLite export
```

> **Note for WeSpeaker `CAM++-LM`**: Older `onnxruntime` versions (e.g. `1.23.x`) miscompile dynamic pooling nodes in upstream `voxceleb_CAM++_LM.onnx`. Use **`onnxruntime>=1.24`** (verified on `1.32.0`) when running `wespeaker_campplus`; `flaxspeaker_base`, `wespeaker_resnet34`, and `wespeaker_ecapa1024` work identically across all versions.

### Python API (Auto-Download from Hugging Face)

```python
from vflite import ONNXVoiceFilterLite

# 1) Flagship strict zero-lookahead causal V1 TSE (~8.1 MB INT8 or ~29.4 MB FP32)
runner = ONNXVoiceFilterLite.from_pretrained(
    "v1_conformer_wav_causal_perm",
    quantized=True,                 # ~8.1 MB INT8 ONNX
    auto_load_speaker_encoder=True, # loads FlaxSpeaker Base INT8 ONNX
)
res = runner.enhance("noisy_mixture.wav", enrolled=["speaker_a.wav"])
enhanced_wav = res["waveform"]      # 16 kHz float32 numpy array

# 2) Multi-user (K >= 2 enrolled speakers) + V2 Joint AEC with far-end reference
aec_runner = ONNXVoiceFilterLite.from_pretrained(
    "v2_joint_aec_wav_causal_full",
    quantized=True,
    auto_load_speaker_encoder=True,
)
aec_res = aec_runner.enhance(
    "mic_with_echo.wav",
    enrolled=["speaker_a.wav", "speaker_b.wav"],
    ref_audio="loudspeaker_playback.wav",
)

# 3) Zero-iSTFT universal STFT-magnitude direct to Whisper / Qwen3 / Nemotron / Zipformer
mag_runner = ONNXVoiceFilterLite.from_pretrained(
    "v1_lstm_mag_causal_perm",
    auto_load_speaker_encoder=True,
)
feat_res = mag_runner.enhance(
    "noisy_mixture.wav",
    enrolled=["speaker_a.wav"],
    asr_targets=["whisper_128", "nemo_128", "kaldi_80"],
)
whisper_mel128 = feat_res["asr_whisper_128"]
```

### CLI Usage

```bash
vflite info
vflite enhance \
  --model v1_conformer_wav_causal_perm \
  --quantized \
  --input mixture.wav \
  --enroll speaker_a.wav \
  --output enhanced.wav
```

---

## Verified 4-ASR Benchmark Matrix (13 Released Checkpoints)

All numbers below are measured directly on the deterministic 360-utterance, 9-condition held-out LibriSpeech `test-clean` mixture suite (`clean_target`, `interferer_0db`, `interferer_5db`, `noise_5db`, `multi_user_k2/k4/k6`, `aec_0db`, `target_absent`) across four modern streaming and foundation ASRs:
- **Streaming Zipformer** (`sherpa-onnx`, 80-dim Kaldi fbank)
- **NVIDIA Nemotron-Speech-Streaming 0.6B** (128-Mel, 160 ms chunks)
- **Whisper `large-v3-turbo`** (128-Mel offline multilingual)
- **`Qwen3-ASR-0.6B`** (128-Mel offline audio-LLM ASR)

**Metrics Guide** (`⬆️` higher is better, `⬇️` lower is better):
- **`Zipformer / Nemotron / Whisper / Qwen3 WER (%) ⬇️`**: Downstream **Word Error Rate** on the enhanced speech across all 4 ASR engines (averaged over the target-present conditions; `Mean 4-ASR WER` is the unweighted mean across the 4 ASRs).
- **`Absent FA (w/utt) ⬇️`**: **Target-Absent False Alarm** — average number of spurious ASR words hallucinated per utterance when the enrolled target speaker is *not* speaking (measures non-target speech suppression).
- **`SI-SDRi (dB) ⬆️`**: **Scale-Invariant Signal-to-Distortion Ratio improvement** over the unprocessed noisy mixture (in decibels; higher = cleaner waveform separation).
- **`STOI ⬆️`**: **Short-Time Objective Intelligibility** score in `[0, 1]` (higher = more intelligible speech).
- **`ONNX FP32/INT8 (MB) ⬇️` & `CPU RTF ⬇️`**: Exported ONNX model sizes (FP32 vs. dynamic INT8, in MB) and single-stream CPU **Real-Time Factor** (`compute_time / audio_duration`; `< 1.0` runs faster than real time).
- **`aec_0db` Condition**: Acoustic echo cancellation stress test with a `0 dB` far-end loudspeaker echo mixed into the microphone signal (`V2 Joint-AEC` receives the far-end reference waveform; `V1` does not).

![Downstream 4-ASR WER and Target-Absent Suppression](docs/assets/fig1_4asr_wer_comparison.png)

| Model / System | Zipformer WER (%) ⬇️ | Nemotron WER (%) ⬇️ | Whisper WER (%) ⬇️ | Qwen3 WER (%) ⬇️ | Absent FA (w/utt) ⬇️ | SI-SDRi (dB) ⬆️ | STOI ⬆️ | ONNX FP32/INT8 (MB) ⬇️ | CPU RTF ⬇️ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle Clean | 4.55 | 3.64 | 4.66 | 2.89 | 0.25 | -- | -- | -- | -- |
| Unprocessed (Noisy) | 46.83 | 51.24 | 29.03 | 46.80 | 13.83 | -- | 0.757 | -- | -- |
| **`v1_scheme_a_flax_causal_perm`** (Causal, Direct FlaxSpeaker) | **25.39** | **26.22** | 17.15 | **17.80** | 5.56 | **+5.12** | **0.822** | 33.0/9.0 | 0.952 |
| **`v1_conformer_wav_causal_perm`** (Flagship Causal, Perm.) | 27.80 | 28.36 | **17.02** | 19.05 | 5.27 | +4.64 | 0.812 | 29.4/8.1 | 0.445 |
| **`v1_conformer_wav_causal_full`** (Causal, Full Research) | 27.83 | 29.06 | 17.34 | 19.99 | 5.08 | +4.67 | 0.816 | 29.4/8.1 | 0.717 |
| **`v1_conformer_wav_noncausal_perm`** (Non-Causal, Perm.) | 26.68 | 29.94 | 20.98 | 21.94 | 9.69 | +4.99 | 0.809 | 29.4/8.1 | 0.699 |
| **`v2_joint_aec_wav_causal_full`** (V2 Joint-AEC, Causal) | 28.69 | 32.49 | 19.24 | 23.12 | 4.58 | +4.24 | 0.801 | 29.5/8.1 | **0.344** |
| **`v1_lstm_mag_causal_perm`** (Edge LSTM Univ.-Mag, `2.56 MB` TFLite) | 32.81 | 37.73 | 21.89 | 29.84 | 5.36 | +1.80 | 0.762 | **9.4/7.2** | **0.330** |
| **`v1_conformer_mag_causal_perm`** (Causal Univ.-Mag, Zero-iSTFT) | 36.53 | 41.21 | 28.07 | 32.91 | **3.24** | +0.86 | 0.735 | 29.4/8.1 | 0.748 |
| **`v1_conformer_mag_noncausal_perm`** (Non-Causal Univ.-Mag) | 35.38 | 44.21 | 28.23 | 36.98 | 4.29 | +1.08 | 0.745 | 29.4/8.1 | 0.488 |
| **`v1_conformer_mel128_noncausal_perm`** (Native 128-Mel) | -- | -- | 27.96 | 34.23 | 4.20 | -- | -- | 18.1/**5.2** | **0.244** |
| **`v1_scheme_a_wespeaker_causal_perm`** (Scheme A WeSpeaker-R34) | 31.50 | 32.83 | 18.25 | 23.33 | 7.00 | +4.03 | 0.806 | 33.0/9.0 | 0.754 |
| **`v1_scheme_b_adapter_wespeaker_resnet34`** (Zero-Audio, 0.65% params) | 30.64 | 32.38 | 20.34 | 21.81 | 5.32 | +3.78 | 0.795 | 29.4/8.1 | 0.595 |
| **`v1_scheme_b_adapter_wespeaker_campplus`** (Zero-Audio, 1.08% params) | 31.47 | 31.82 | 21.03 | 23.28 | 5.91 | +3.62 | 0.789 | 29.6/8.2 | 0.756 |
| **`v1_scheme_b_adapter_wespeaker_ecapa1024`** (Zero-Audio, 0.54% params) | 33.21 | 34.28 | 21.78 | 25.72 | 5.08 | +3.24 | 0.781 | 29.4/8.1 | 0.712 |

### V2 Joint Acoustic Echo Cancellation (`aec_0db` Condition)

![Multi-User Scaling and V2 Joint AEC](docs/assets/fig2_multiuser_and_aec.png)

| System | `aec_0db` SI-SDRi ⬆️ | Zipformer WER (%) ⬇️ | Nemotron WER (%) ⬇️ | Whisper WER (%) ⬇️ | Qwen3 WER (%) ⬇️ | Clean Speech Mean WER (%) ⬇️ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle Clean | -- | 6.77 | 3.03 | 4.99 | 2.67 | 3.27 |
| Unprocessed (`0 dB` echo) | -- | 61.14 | 42.25 | 26.92 | 51.34 | 3.27 |
| V1 Causal CRM (no far-end ref) | +5.28 dB | 32.98 | 25.13 | 15.33 | 14.44 | 3.36 |
| **V2 Joint-AEC Causal CRM (`RTF=0.344`)** | **+9.96 dB** | **14.97** (`-75.5%`) | **13.55** (`-67.9%`) | **9.27** (`-65.6%`) | **7.13** (`-86.1%`) | 3.64 (`Whisper 5.34%`) |

### Zero-Audio Cross-Encoder Portability (Scheme A vs. Scheme B)

![Scheme A vs Scheme B Comparison](docs/assets/fig3_scheme_a_vs_b.png)

Adapt the 100%-frozen `7.59M` backbone to **any custom speaker encoder** in ~1 minute on CPU with zero audio mixing:

```bash
python scripts/align_speaker_adapter.py \
  --base-ckpt flax_model_best.msgpack \
  --base-config config.yml \
  --base-encoder flaxspeaker_base \
  --base-embeddings emb_flaxspeaker_base.npz \
  --new-encoder wespeaker_resnet34 \
  --new-embeddings emb_wespeaker_resnet34.npz \
  --output-dir exports/my_custom_adapter \
  --config-out exports/my_custom_adapter/config.yml
```

| Adaptation Paradigm | Speaker Encoder | Trainable Params ⬇️ | SI-SDRi (dB) ⬆️ | Mean 4-ASR WER (%) ⬇️ | Mean Absent FA ⬇️ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Scheme A (Full 30k-step Train) | FlaxSpeaker Base (256-D) | 8.53M (100%) | +5.12 | **21.64** | 5.56 |
| Scheme B (Base Backbone) | FlaxSpeaker Base (256-D) | 7.59M (100%) | +4.64 | 23.06 | 5.27 |
| Scheme A (Full 30k-step Train) | WeSpeaker ResNet34-LM (256-D) | 8.53M (100%) | +4.03 | 26.48 | 7.00 |
| Scheme B (Audio-Mixture E2E FT) | WeSpeaker ResNet34-LM (256-D) | 49.5K (0.65%) | +2.37 | 34.21 | 5.61 |
| **Scheme B (Zero-Audio Distill, 75s CPU)** | **WeSpeaker ResNet34-LM (256-D)** | **49.5K (0.65%)** | **+3.78** | **26.29** | **5.32** |
| **Scheme B (Zero-Audio Distill, 83s CPU)** | **WeSpeaker CAM++-LM (512-D)** | **82.4K (1.08%)** | **+3.62** | **26.90** | **5.91** |
| **Scheme B (Zero-Audio Distill, 57s CPU)** | **WeSpeaker ECAPA-1024 (192-D)** | **41.2K (0.54%)** | **+3.24** | **28.75** | **5.08** |

### FP32 vs. INT8 ONNX Quantization Parity

| Checkpoint | Precision | ONNX Size ⬇️ | SI-SDRi (dB) ⬆️ | Mean 4-ASR WER (%) ⬇️ |
| :--- | :---: | ---: | ---: | ---: |
| `v1_conformer_wav_causal_perm` | FP32 / **INT8** | 29.4 MB / **8.1 MB** | +4.64 / **+4.63** | 23.06 / **23.34** (`+0.28 pp`) |
| `v2_joint_aec_wav_causal_full` | FP32 / **INT8** | 29.5 MB / **8.1 MB** | +4.24 / **+4.25** | 25.89 / **25.55** (`-0.34 pp`) |
| `v1_conformer_mag_causal_perm` | FP32 / **INT8** | 29.4 MB / **8.1 MB** | +0.86 / **+0.92** | 34.68 / **34.41** (`-0.27 pp`) |

---

## Demo & Testing

- **Live In-Browser Demo (Zero-Server ONNX WASM)**: [huggingface.co/spaces/wq2012/voicefilter-lite](https://huggingface.co/spaces/wq2012/voicefilter-lite) — runs `FlaxSpeaker Base INT8` + `vflite` INT8 checkpoints (`V1 Causal`, `V2 Joint AEC`, `Scheme-A`, `Non-Causal`, `Ultra-Light LSTM`) completely inside your browser at `~0.4×` real time with 6 held-out acoustic scenarios, synced A/B playback, microphone recording, and custom file uploads.
- **Local Gradio CPU Demo**: Run `python hf_space/app.py` (supports all V1/V2 checkpoints, multi-user enrollment, and spectrogram visualization).
- **Unit Tests & Streaming Parity Suite**:
  ```bash
  pip install -e ".[train,export,dev]"
  bash run_tests.sh
  ```

---

## Citations

If you use `vflite`, its pretrained checkpoints, or the companion survey/benchmark in your research, please cite [`CITATION.cff`](CITATION.cff) and the original VoiceFilter-Lite papers:

- **VoiceFilter-Lite** (Interspeech 2020, [arXiv:2009.04323](https://arxiv.org/abs/2009.04323))
- **VoiceFilter** (Interspeech 2019, [arXiv:1810.04826](https://arxiv.org/abs/1810.04826))
- **Multi-user VoiceFilter-Lite** (ASRU 2021, [arXiv:2107.01201](https://arxiv.org/abs/2107.01201))
- **Closing the Gap between Single-User and Multi-User VoiceFilter-Lite** (Odyssey 2022, [arXiv:2202.12169](https://arxiv.org/abs/2202.12169))
- **Conditional Conformer** (ICASSP 2023)
- **Joint AEC + SE + TSE ASR Frontend** (ASRU 2021 [arXiv:2111.09935](https://arxiv.org/abs/2111.09935) & Interspeech 2022 [arXiv:2209.06410](https://arxiv.org/abs/2209.06410))
- **FlaxSpeaker** ([arXiv:2612.45261](https://arxiv.org/abs/2612.45261))
