#!/usr/bin/env python3
"""Scan public speech, noise, and RIR corpora into layered JSONL manifests.

Enforces clean-target separation (only studio/near-field corpora enter
`clean_targets.jsonl`, while noisy/in-the-wild corpora enter `interferers.jsonl`)
and tags every entry with its license tier (`permissive` vs `full_research`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import soundfile as sf

from vflite.mixer import PERMISSIVE_CORPORA, UtteranceEntry, save_manifest_jsonl

AUDIO_EXTS = {".wav", ".flac", ".ogg"}


def _audio_duration_sec(path: Path) -> float:
    try:
        info = sf.info(str(path))
        return float(info.frames) / float(max(info.samplerate, 1))
    except Exception:
        return 0.0


def _scan_files_parallel(
    paths: List[Path],
    builder: Callable[[Path, float], UtteranceEntry],
    *,
    min_sec: float = 1.5,
    workers: int = 16,
) -> List[UtteranceEntry]:
    if not paths:
        return []

    def _check(p: Path) -> Optional[UtteranceEntry]:
        dur = _audio_duration_sec(p)
        if dur < min_sec:
            return None
        return builder(p, round(dur, 3))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(_check, paths))
    return [item for item in res if item is not None]


def scan_librispeech_split(
    root: Path, split: str, *, min_sec: float = 1.5, workers: int = 16
) -> List[UtteranceEntry]:
    split_dir = root / split
    if not split_dir.is_dir():
        return []
    paths = sorted(split_dir.rglob("*.flac"))
    return _scan_files_parallel(
        paths,
        lambda p, dur: UtteranceEntry(
            audio_path=str(p.resolve()),
            speaker_id=f"ls_{p.parts[-3]}",
            corpus="librispeech",
            role="clean_target",
            duration_sec=dur,
            license_tier="permissive",
        ),
        min_sec=min_sec,
        workers=workers,
    )


def scan_vctk(
    root: Path, *, min_sec: float = 1.5, workers: int = 16
) -> List[UtteranceEntry]:
    if not root.is_dir():
        return []
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    return _scan_files_parallel(
        paths,
        lambda p, dur: UtteranceEntry(
            audio_path=str(p.resolve()),
            speaker_id=f"vctk_{p.parent.name}",
            corpus="vctk",
            role="clean_target",
            duration_sec=dur,
            license_tier="permissive",
        ),
        min_sec=min_sec,
        workers=workers,
    )


def scan_generic_speaker_dir(
    root: Path,
    corpus: str,
    role: str,
    *,
    min_sec: float = 1.5,
    max_files: int = 0,
    workers: int = 16,
) -> List[UtteranceEntry]:
    if not root.is_dir():
        return []
    tier = "permissive" if corpus.lower() in PERMISSIVE_CORPORA else "full_research"
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if max_files > 0:
        paths = paths[:max_files]
    return _scan_files_parallel(
        paths,
        lambda p, dur: UtteranceEntry(
            audio_path=str(p.resolve()),
            speaker_id=f"{corpus}_{p.parent.name}",
            corpus=corpus,
            role=role,
            duration_sec=dur,
            license_tier=tier,
        ),
        min_sec=min_sec,
        workers=workers,
    )


def scan_noise_or_rir(
    root: Path, corpus: str, role: str, *, min_sec: float = 0.05, workers: int = 16
) -> List[UtteranceEntry]:
    if not root.is_dir():
        return []
    tier = "permissive" if corpus.lower() in PERMISSIVE_CORPORA else "full_research"
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    return _scan_files_parallel(
        paths,
        lambda p, dur: UtteranceEntry(
            audio_path=str(p.resolve()),
            speaker_id=f"{corpus}_{role}",
            corpus=corpus,
            role=role,
            duration_sec=dur,
            license_tier=tier,
        ),
        min_sec=min_sec,
        workers=workers,
    )


def scan_mls_manifest(
    manifest_path: Path, *, min_sec: float = 1.5
) -> List[UtteranceEntry]:
    if not manifest_path.is_file():
        return []
    raw_items = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: List[UtteranceEntry] = []
    for item in raw_items:
        dur = float(item.get("duration_sec", 0.0))
        if dur < min_sec:
            continue
        p = Path(item["audio_path"])
        if not p.is_file():
            continue
        out.append(
            UtteranceEntry(
                audio_path=str(p.resolve()),
                speaker_id=f"mls_{item['speaker_id']}",
                corpus="mls",
                role="clean_target",
                duration_sec=round(dur, 3),
                license_tier="permissive",
            )
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build layered vflite JSONL manifests.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--librispeech-dir", default=None)
    parser.add_argument("--mls-dir", default=None)
    parser.add_argument("--vctk-dir", default=None)
    parser.add_argument("--libritts-dir", default=None)
    parser.add_argument("--voxceleb-dir", default=None)
    parser.add_argument("--cnceleb-dir", default=None)
    parser.add_argument("--musan-dir", default=None)
    parser.add_argument("--rirs-dir", default=None)
    parser.add_argument("--max-per-corpus", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    clean_train: List[UtteranceEntry] = []
    clean_dev: List[UtteranceEntry] = []
    clean_test: List[UtteranceEntry] = []
    interferers: List[UtteranceEntry] = []
    noises: List[UtteranceEntry] = []
    rirs: List[UtteranceEntry] = []

    if args.librispeech_dir:
        ls_root = Path(args.librispeech_dir)
        for sp in ("train-clean-100", "train-clean-360", "train-other-500"):
            clean_train.extend(scan_librispeech_split(ls_root, sp, workers=args.workers))
        clean_dev.extend(scan_librispeech_split(ls_root, "dev-clean", workers=args.workers))
        clean_test.extend(scan_librispeech_split(ls_root, "test-clean", workers=args.workers))

    if args.mls_dir:
        mls_root = Path(args.mls_dir)
        clean_train.extend(scan_mls_manifest(mls_root / "train_manifest.json"))
        clean_dev.extend(scan_mls_manifest(mls_root / "dev_manifest.json"))
        clean_test.extend(scan_mls_manifest(mls_root / "test_manifest.json"))

    if args.vctk_dir:
        clean_train.extend(scan_vctk(Path(args.vctk_dir), workers=args.workers))

    if args.libritts_dir:
        clean_train.extend(
            scan_generic_speaker_dir(
                Path(args.libritts_dir),
                "libritts",
                "clean_target",
                max_files=args.max_per_corpus,
                workers=args.workers,
            )
        )

    interferers.extend(clean_train)
    if args.voxceleb_dir:
        interferers.extend(
            scan_generic_speaker_dir(
                Path(args.voxceleb_dir),
                "voxceleb1",
                "interferer",
                max_files=args.max_per_corpus,
                workers=args.workers,
            )
        )
    if args.cnceleb_dir:
        interferers.extend(
            scan_generic_speaker_dir(
                Path(args.cnceleb_dir),
                "cnceleb1",
                "interferer",
                max_files=args.max_per_corpus,
                workers=args.workers,
            )
        )

    if args.musan_dir:
        musan_root = Path(args.musan_dir)
        for sub in ("noise", "music"):
            noises.extend(
                scan_noise_or_rir(
                    musan_root / sub, "musan", "noise", min_sec=1.0, workers=args.workers
                )
            )

    if args.rirs_dir:
        rirs.extend(
            scan_noise_or_rir(
                Path(args.rirs_dir), "rirs_noises", "rir", min_sec=0.05, workers=args.workers
            )
        )

    manifests: List[Tuple[str, List[UtteranceEntry]]] = [
        ("clean_train.jsonl", clean_train),
        ("clean_dev.jsonl", clean_dev),
        ("clean_test.jsonl", clean_test),
        ("interferers.jsonl", interferers),
        ("noises.jsonl", noises),
        ("rirs.jsonl", rirs),
    ]
    for fname, items in manifests:
        save_manifest_jsonl(items, out_dir / fname)
        print(f"Wrote {len(items):7d} entries -> {out_dir / fname}", flush=True)


if __name__ == "__main__":
    main()
