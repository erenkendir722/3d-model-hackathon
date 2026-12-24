#!/usr/bin/env python3
"""Videodan baş taraması (make scan). Sahip: Eren.

Kullanım:
    make scan KISI=<kisi>              # data/capture/<kisi>/A/video.* → data/eval/<kisi>/_tarama/video
    make scan KISI=<kisi> BASTAN=1     # var olan taramayı silip baştan
    cd backend && uv run python ../scripts/scan_head.py --video YOL --out KLASÖR [--bastan]

NVIDIA GPU ve Docker gerekir (`make doctor`). RTX 3090'da bir saatten uzun sürebilir; yarıda kalırsa aynı komut kaldığı
adımdan sürer. Tarama bitince ayar gerekmez: uygulamaya aynı video yüklenince saç ve kulaklar taramadan gelir.
Gizlilik (CLAUDE.md §3): her şey yerelde; ekrana yalnız sayı yazılır.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
VIDEO_SUFFIXES = {".mov", ".mp4", ".m4v"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Videodan baş taraması")
    ap.add_argument("kisi", nargs="?")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--bastan", action="store_true")
    args = ap.parse_args()
    if args.kisi:
        found = sorted(
            p
            for p in (REPO / "data" / "capture" / args.kisi / "A").glob("video.*")
            if p.suffix.lower() in VIDEO_SUFFIXES
        )
        args.video = args.video or (found[0] if found else None)
        args.out = args.out or REPO / "data" / "eval" / args.kisi / "_tarama" / "video"
    if args.video is None or args.out is None:
        print("Video bulunamadı: data/capture/<kisi>/A/video.mov (ya da .mp4) bekleniyor.", file=sys.stderr)
        return 2
    warnings.filterwarnings("ignore")
    from app.pipeline.io import UnsupportedFileError
    from app.config import get_settings
    from app.pipeline.scan.run import ScanError, find_scan, run_scan

    out = args.out.resolve()
    try:
        state = run_scan(args.video, out, restart=args.bastan, say=lambda m: print(m, flush=True))
    except (ScanError, UnsupportedFileError) as exc:
        print(f"Tarama yapılamadı: {exc}", file=sys.stderr)
        return 1
    except (subprocess.SubprocessError, RuntimeError) as exc:
        tail = getattr(exc, "stderr", None) or exc
        print(f"Tarama yarıda kaldı: {tail}\nAynı komut kaldığı adımdan sürer.", file=sys.stderr)
        return 1
    for w in state["warnings"]:
        print(f"UYARI: {w}")
    found = find_scan(args.video, get_settings().scan_root)
    if found is not None and found.resolve() == out:
        print("\nTarama hazır. Uygulamaya aynı video dosyası yüklenince modelin saçı ve kulakları taramadan gelir.")
    else:
        print(
            "\nTarama hazır, ama uygulamanın aradığı yerde değil (data/eval/<kisi>/_tarama/<ad>). Denemek için .env "
            f"dosyasına şunu yazın (bütün modellere uygulanır):\nBURUN_SCAN_DIR={out}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
