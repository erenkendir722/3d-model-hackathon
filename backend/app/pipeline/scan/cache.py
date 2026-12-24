"""Taramanın yanında saklanan ara sonuçlar. Sahip: Eren.

Nokta başına saç oyu (points.py) yalnız taramaya, uygulamanın videodan seçtiği kareler (io.extract_video_frames) yalnız
videoya bağlıdır: her modelde aynı çıkarlar ama her seferinde birkaç saniye sürerler. İlk hesaplandıklarında tarama
klasörüne yazılır, sonraki modellerde oradan okunurlar. `make scan` ikisini de taramanın sonunda yazar (run.py).

Dosya, kaynağının damgasıyla birlikte saklanır. Kaynak değiştiyse, dosya bozuksa ya da yazılamıyorsa sonuç yeniden
hesaplanır; akış hiçbirinde durmaz.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np

from app.pipeline import io as video_io

log = logging.getLogger(__name__)

FRAMES_CACHE = "video_frames.npz"  # iş klasöründe; run.STEPS["check"] siler
FRAMES_VERSION = 1  # io.extract_video_frames başka kare seçer ya da başka çözerse artır


def read(path: Path, stamp: str) -> dict[str, np.ndarray] | None:
    """path'teki diziler; dosya yoksa, okunamıyorsa ya da damgası `stamp` değilse None."""
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["stamp"]) != stamp:
                return None
            return {name: data[name] for name in data.files if name != "stamp"}
    except FileNotFoundError:
        return None
    except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile, zlib.error):
        log.warning("saklanan ara sonuç okunamadı, yeniden hesaplanıyor: %s", path.name)
        return None


def write(path: Path, stamp: str, arrays: dict[str, np.ndarray]) -> None:
    """Dizileri damgasıyla yazar; dosya ya eskisi ya yenisidir, yarım kalmaz. Yazılamazsa yalnız günlüğe düşer."""
    part = path.with_name(f".{path.name}.{os.getpid()}-{threading.get_ident()}")
    try:
        with part.open("wb") as out:
            np.savez(out, stamp=np.array(stamp), **arrays)
        os.replace(part, path)
    except OSError:
        log.warning("ara sonuç saklanamadı: %s", path.name, exc_info=True)
        part.unlink(missing_ok=True)


def video_frames(
    work: Path, video: Path, max_frames: int, deadline_s: float = float("inf")
) -> list[video_io.VideoFrame]:
    """io.extract_video_frames, iş klasöründeki kopyasından; yoksa videodan çözülür ve saklanır. work bu videonun kendi
    taraması olmalı (run.find_scan ya da run_scan): kopya, videonun oradaki özetine (scan.json) bağlıdır."""
    path = Path(work) / FRAMES_CACHE
    source = json.loads((Path(work) / "scan.json").read_text(encoding="utf-8"))["video"]
    rule = [max_frames, video_io.VIDEO_LONG_EDGE, video_io._CANDIDATES_PER_SLICE, video_io._SHARPNESS_EDGE]
    stamp = json.dumps([FRAMES_VERSION, source, rule])
    kept = read(path, stamp)
    if kept is not None:
        rows = zip(kept["rgb"], kept["index"], kept["t"], kept["sharpness"], strict=True)
        return [video_io.VideoFrame(rgb, int(i), float(t), float(s)) for rgb, i, t, s in rows]
    t0 = time.perf_counter()
    frames = video_io.extract_video_frames(video, max_frames=max_frames, deadline_s=deadline_s)
    complete = time.perf_counter() - t0 < deadline_s  # süre dolduysa videonun sonu eksiktir: saklanmaz
    if complete and frames and len({f.rgb.shape for f in frames}) == 1:
        write(
            path,
            stamp,
            {
                "rgb": np.stack([f.rgb for f in frames]),
                "index": np.array([f.index for f in frames]),
                "t": np.array([f.t for f in frames]),
                "sharpness": np.array([f.sharpness for f in frames]),
            },
        )
    return frames
