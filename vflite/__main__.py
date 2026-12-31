"""Command-line interface for vflite (`vflite enhance | enroll | info`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import soundfile as sf

from vflite import __version__
from vflite.runtime import ONNXVoiceFilterLite
from vflite.speakers import ONNXSpeakerEncoder, PRETRAINED_SPEAKER_ENCODERS


def _cmd_info(_args: argparse.Namespace) -> None:
    payload = {
        "package": "vflite",
        "version": __version__,
        "speaker_encoders": {
            k: {
                "family": v.family,
                "hf_repo_id": v.hf_repo_id,
                "embedding_dim": v.embedding_dim,
                "license": v.license_name,
                "tier": v.tier,
            }
            for k, v in PRETRAINED_SPEAKER_ENCODERS.items()
        },
    }
    print(json.dumps(payload, indent=2))


def _cmd_enroll(args: argparse.Namespace) -> None:
    encoder = ONNXSpeakerEncoder.from_pretrained(
        args.encoder, local_model_dir=args.encoder_dir
    )
    embs, mask = encoder.enroll_multi_user(args.audio)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, embeddings=embs, mask=mask, encoder_id=args.encoder)
    print(f"Saved {int(mask.sum())} enrolled embedding(s) to {out} (dim={embs.shape[-1]})")


def _cmd_enhance(args: argparse.Namespace) -> None:
    encoder = None
    if args.enroll_audio:
        encoder = ONNXSpeakerEncoder.from_pretrained(
            args.encoder, local_model_dir=args.encoder_dir
        )
        enrolled = args.enroll_audio
    elif args.enroll_npz:
        data = np.load(args.enroll_npz)
        enrolled = (data["embeddings"], data["mask"])
    else:
        raise SystemExit("Provide either --enroll-audio or --enroll-npz")

    runner = ONNXVoiceFilterLite(
        args.model_onnx, args.config, speaker_encoder=encoder
    )
    res = runner.enhance(
        args.input,
        enrolled,
        ref_audio=args.ref_audio,
        asr_targets=args.asr_target,
    )
    if "waveform" in res and args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        sf.write(args.output, res["waveform"], runner.cfg.audio.sample_rate)
        print(f"Wrote enhanced waveform to {args.output}")
    if args.asr_target and args.output_features:
        out_f = Path(args.output_features)
        out_f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_f, **{k: v for k, v in res.items() if k.startswith("asr_")})
        print(f"Wrote ASR feature arrays to {out_f}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="vflite",
        description="VoiceFilter-Lite CLI for streaming/offline target speaker extraction.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show version and supported speaker encoders.")
    p_info.set_defaults(func=_cmd_info)

    p_enroll = sub.add_parser("enroll", help="Extract speaker embedding(s) to .npz.")
    p_enroll.add_argument("--audio", nargs="+", required=True)
    p_enroll.add_argument("--output", required=True)
    p_enroll.add_argument("--encoder", default="flaxspeaker_base")
    p_enroll.add_argument("--encoder-dir", default=None)
    p_enroll.set_defaults(func=_cmd_enroll)

    p_enh = sub.add_parser("enhance", help="Enhance audio or extract ASR features.")
    p_enh.add_argument("--model-onnx", required=True)
    p_enh.add_argument("--config", required=True)
    p_enh.add_argument("--input", required=True)
    p_enh.add_argument("--output", default=None)
    p_enh.add_argument("--output-features", default=None)
    p_enh.add_argument("--enroll-audio", nargs="+", default=None)
    p_enh.add_argument("--enroll-npz", default=None)
    p_enh.add_argument("--ref-audio", default=None, help="V2 far-end AEC reference audio.")
    p_enh.add_argument("--encoder", default="flaxspeaker_base")
    p_enh.add_argument("--encoder-dir", default=None)
    p_enh.add_argument("--asr-target", nargs="*", default=None)
    p_enh.set_defaults(func=_cmd_enhance)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
