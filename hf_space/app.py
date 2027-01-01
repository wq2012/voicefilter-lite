"""Interactive Hugging Face Gradio Space for VoiceFilter-Lite (vflite).

Runs 100% on CPU using zero-JAX, zero-PyTorch ONNX Runtime (`vflite`) with
pretrained checkpoints hosted on `wq2012/voicefilter-lite`:
  - Single-User & Multi-User (K >= 1) Target Speaker Extraction (V1)
  - Joint Acoustic Echo Cancellation + SE + TSE with Far-End Reference (V2)
  - Pluggable Speaker Encoders (FlaxSpeaker Base, WeSpeaker ResNet34-LM, CAM++-LM)
  - Interactive spectrogram comparison (Noisy Mixture vs. Extracted Target Speech)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import tempfile
from typing import Optional, Tuple

import gradio as gr
import matplotlib
import numpy as np
import soundfile as sf

from vflite.runtime import ONNXVoiceFilterLite, PRETRAINED_VFLITE_MODELS
from vflite.speakers import ONNXSpeakerEncoder, load_audio_16k


DEMO_MODELS = [
    "v1_conformer_wav_causal_perm",
    "v1_conformer_wav_noncausal_perm",
    "v1_conformer_wav_causal_full",
    "v2_joint_aec_wav_causal_full",
    "v1_conformer_mag_causal_perm",
    "v1_lstm_mag_causal_perm",
    "v1_scheme_b_adapter_wespeaker_resnet34",
    "v1_scheme_b_adapter_wespeaker_campplus",
    "v1_scheme_b_adapter_wespeaker_ecapa1024",
]


@lru_cache(maxsize=6)
def _load_model(model_id: str, quantized: bool) -> Tuple[ONNXVoiceFilterLite, ONNXSpeakerEncoder]:
    spec = PRETRAINED_VFLITE_MODELS[model_id]
    spk = ONNXSpeakerEncoder.from_pretrained(spec.speaker_encoder)
    runner = ONNXVoiceFilterLite.from_pretrained(
        model_id, quantized=quantized, speaker_encoder=spk, intra_op_num_threads=2
    )
    return runner, spk


def _plot_spectrograms(noisy: np.ndarray, enhanced: np.ndarray, sr: int = 16000):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 4.8), sharex=True)
    for ax, wav, title in [
        (axes[0], noisy, "Input Mixture (Noisy / Overlapping / Echo)"),
        (axes[1], enhanced, "VoiceFilter-Lite Extracted Target Speech"),
    ]:
        ax.specgram(wav, NFFT=512, Fs=sr, noverlap=352, cmap="magma")
        ax.set_ylabel("Hz")
        ax.set_title(title, fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout()
    return fig


def run_demo(
    model_id: str,
    quantized: bool,
    mixture_path: Optional[str],
    enroll1_path: Optional[str],
    enroll2_path: Optional[str],
    ref_path: Optional[str],
):
    if not mixture_path:
        raise gr.Error("Please upload or record a noisy mixture audio clip.")
    enrolls = [p for p in (enroll1_path, enroll2_path) if p]
    if not enrolls:
        raise gr.Error("Please provide at least one target speaker enrollment clip (3-10s).")

    runner, _ = _load_model(model_id, bool(quantized))
    noisy_wav = load_audio_16k(mixture_path, sample_rate=16000)
    res = runner.enhance(
        noisy_wav,
        enrolls,
        ref_audio=ref_path if (runner.cfg.model.enable_aec and ref_path) else None,
    )
    enh_wav = res.get("waveform")
    if enh_wav is None:
        raise gr.Error(
            "Selected model outputs ASR Mel features directly without waveform synthesis."
        )

    out_dir = Path(tempfile.mkdtemp(prefix="vflite_demo_"))
    out_wav = out_dir / "enhanced.wav"
    sf.write(out_wav, enh_wav, 16000)
    fig = _plot_spectrograms(noisy_wav, enh_wav, sr=16000)
    spec = PRETRAINED_VFLITE_MODELS[model_id]
    info = (
        f"**Model**: `{model_id}` ({'INT8' if quantized else 'FP32'} ONNX) | "
        f"**Causality**: `{'Strict Causal' if spec.causal else 'Non-Causal'}` | "
        f"**Speaker Encoder**: `{spec.speaker_encoder}` | "
        f"**Enrolled Speakers**: `{len(enrolls)}` | "
        f"**AEC**: `{'Enabled' if spec.enable_aec else 'Disabled'}`"
    )
    return str(out_wav), fig, info


with gr.Blocks(title="VoiceFilter-Lite (vflite) — Streaming TSE & Joint AEC") as demo:
    gr.Markdown(
        """
        # VoiceFilter-Lite (`vflite`) — Open-Source Target Speaker Extraction
        Extract **one or multiple enrolled speakers** (V1) and cancel
        **far-end playback echo** (V2 Joint AEC) using lightweight
        **ONNX Runtime CPU** models (`~8 MB` INT8, zero JAX / PyTorch / TF).

        - **GitHub**: [wq2012/voicefilter-lite](https://github.com/wq2012/voicefilter-lite)
        - **Models**: [HF Hub](https://huggingface.co/wq2012/voicefilter-lite)
        - **Install**: `pip install vflite`
        """
    )
    with gr.Row():
        model_dd = gr.Dropdown(
            choices=DEMO_MODELS,
            value="v1_conformer_wav_causal_perm",
            label="Pretrained VoiceFilter-Lite Model",
        )
        quant_cb = gr.Checkbox(value=False, label="Use INT8 Quantized ONNX (~8 MB)")
    with gr.Row():
        mix_in = gr.Audio(type="filepath", label="Noisy / Overlapping Mixture Audio")
        ref_in = gr.Audio(type="filepath", label="Optional Far-End Reference (for V2 Joint AEC)")
    with gr.Row():
        enr1_in = gr.Audio(type="filepath", label="Enrolled Speaker #1 (Required, 3-10s)")
        enr2_in = gr.Audio(type="filepath", label="Enrolled Speaker #2 (Optional Multi-User)")
    run_btn = gr.Button("Extract Target Speech", variant="primary")
    status_md = gr.Markdown()
    out_audio = gr.Audio(type="filepath", label="Extracted Target Speech (16 kHz)")
    out_plot = gr.Plot(label="Spectrogram Comparison")

    run_btn.click(
        fn=run_demo,
        inputs=[model_dd, quant_cb, mix_in, enr1_in, enr2_in, ref_in],
        outputs=[out_audio, out_plot, status_md],
    )

if __name__ == "__main__":
    demo.launch()
