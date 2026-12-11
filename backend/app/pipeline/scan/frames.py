"""Tarama için videodan kare seçimi (Faz 2.2). Sahip: Eren.

Yol 1 videodan 24 kare alır, uzun kenarı 1280 px'e küçültür (io.extract_video_frames); tarama için az ve küçük.
Burada 120–200 kare seçilir, tam çözünürlükte yazılır (COLMAP'in girdisi).

İki geçiş, bellekte tam çözünürlüklü tek kare durur:
1. Video çözülür; her k. aday karede küçük kopyada baş pozu (MediaPipe yaw, pitch) ve yüz bölgesinin netliği
   ölçülür. Netlik yüz kutusunda: arka plan net olsa da baş dönerken bulanıklık yüzdedir.
2. Seçim: kareler başın kat ettiği toplam açı boyunca (|Δyaw| ve |Δpitch|) eşit aralıklarla seçilir; her
   aralıktan en net aday alınır. Baş hızlı döndüğü yerde de açılar eşit dağılır, kareler zaman sırasını korur
   (COLMAP sıralı eşleme). Yüz bulunamayan adayın açısı komşularından doğrusal doldurulur. Baş hiç dönmüyorsa
   (açı < SCAN_MIN_ANGLE_DEG) seçim zamana göre eşit aralıklıdır. Netliği medyanın SCAN_BLUR_FRAC'ından az olan
   aday, aralıkta başka aday varsa seçilmez.
3. Seçilen kareler ikinci çözmede döndürülüp tam çözünürlükte JPEG olarak yazılır.

HDR (HLG) videonun ton eşlemesi burada yapılmaz: poz ve yüzey için gerekmez, doku pişirmesi kendi eşlemesini
yapar (texture_video_tone).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SCAN_TARGET_FRAMES = 160  # plan 2.2: 120–200
SCAN_CANDIDATES_PER_FRAME = 3  # aday kare sayısı ≈ hedefin bu katı
SCAN_POSE_EDGE = 640  # baş pozu bu uzun kenarda ölçülür
SCAN_FACE_SHARPNESS_PX = 256  # yüz kutusu bu genişliğe ölçeklenip netliği ölçülür
SCAN_FRAME_SHARPNESS_EDGE = 480  # yüz yoksa bütün kare bu uzun kenarda
SCAN_BLUR_FRAC = 0.3
SCAN_MIN_ANGLE_DEG = 10.0
SCAN_JPEG_QUALITY = 95


@dataclass
class Candidate:
    index: int  # videodaki kare numarası
    t: float  # saniye
    yaw: float | None  # derece; None = yüz bulunamadı
    pitch: float | None
    sharpness: float


@dataclass
class ScanFrame:
    index: int
    t: float
    yaw: float  # doldurulmuş (yüz yoksa komşulardan)
    pitch: float
    sharpness: float
    face: bool  # bu karede yüz bulundu mu
    file: str  # images/ altındaki dosya adı


def _sharpness(gray: np.ndarray) -> float:
    import cv2

    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def _candidate_scores(small_rgb: np.ndarray) -> tuple[float | None, float | None, float]:
    """Küçük RGB karede (yaw, pitch, netlik). Yüz yoksa (None, None, bütün karenin netliği)."""
    import cv2

    from app.pipeline.io import _resize_long
    from app.pipeline.landmarks import detect

    obs = None
    try:
        obs = detect(small_rgb)
    except Exception:  # yüz noktası modeli hata verirse aday yüzsüz sayılır
        log.debug("tarama adayında yüz noktası hatası", exc_info=True)
    gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
    if obs is None:
        return None, None, _sharpness(_resize_long(gray, SCAN_FRAME_SHARPNESS_EDGE))
    x1, y1, x2, y2 = (round(v) for v in obs.face_bbox)
    h, w = gray.shape
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return float(obs.yaw), float(obs.pitch), _sharpness(_resize_long(gray, SCAN_FRAME_SHARPNESS_EDGE))
    face = gray[y1:y2, x1:x2]
    scale = SCAN_FACE_SHARPNESS_PX / face.shape[1]
    face = cv2.resize(
        face, (SCAN_FACE_SHARPNESS_PX, max(1, round(face.shape[0] * scale))), interpolation=cv2.INTER_AREA
    )
    return float(obs.yaw), float(obs.pitch), _sharpness(face)


def _fill_angles(cands: list[Candidate]) -> tuple[np.ndarray, np.ndarray]:
    """Yüz bulunamayan adayların açısı zamana göre doğrusal; uçlarda en yakın ölçüm. Hiç yüz yoksa sıfır."""
    t = np.array([c.t for c in cands], np.float64)
    known = np.array([c.yaw is not None for c in cands])
    if not known.any():
        return np.zeros(len(cands)), np.zeros(len(cands))
    yaw = np.interp(t, t[known], [c.yaw for c in cands if c.yaw is not None])
    pitch = np.interp(t, t[known], [c.pitch for c in cands if c.pitch is not None])
    return yaw, pitch


def select_frames(cands: list[Candidate], target: int = SCAN_TARGET_FRAMES) -> list[int]:
    """Adaylardan seçilenlerin sırası (cands içindeki konum, artan). Bkz. modül belgesi, adım 2."""
    if not cands:
        return []
    target = max(1, min(target, len(cands)))
    yaw, pitch = _fill_angles(cands)
    if len(yaw) >= 5:  # MediaPipe açısındaki kare kare titremeyi bastır (5'li medyan)
        from scipy.ndimage import median_filter

        yaw, pitch = median_filter(yaw, size=5, mode="nearest"), median_filter(pitch, size=5, mode="nearest")
    step = np.hypot(np.diff(yaw), np.diff(pitch))
    arc = np.concatenate([[0.0], np.cumsum(step)])
    if arc[-1] < SCAN_MIN_ANGLE_DEG:  # baş dönmüyor: zamana göre
        arc = np.array([c.t for c in cands], np.float64)
        arc = arc - arc[0]
    total = float(arc[-1])
    sharp = np.array([c.sharpness for c in cands])
    blurry = sharp < SCAN_BLUR_FRAC * float(np.median(sharp))
    if total <= 0:
        return [int(np.argmax(sharp))]
    edges = np.linspace(0.0, total, target + 1)
    slot = np.minimum(np.searchsorted(edges, arc, side="right") - 1, target - 1)
    chosen = []
    for k in range(target):
        members = np.flatnonzero(slot == k)
        if len(members) == 0:
            continue
        good = members[~blurry[members]]
        pool = good if len(good) else members
        chosen.append(int(pool[np.argmax(sharp[pool])]))
    return sorted(set(chosen))


def extract_scan_frames(
    video: Path,
    out_dir: Path,
    target: int = SCAN_TARGET_FRAMES,
    deadline_s: float = 300.0,
) -> list[ScanFrame]:
    """Seçilen kareleri out_dir/images/ altına tam çözünürlükte yazar, out_dir/frames.json'a özet bırakır.

    Döner: seçilen kareler (zaman sırasıyla). Video açılamazsa UnsupportedFileError (io.py)."""
    import cv2

    from app.pipeline.io import UnsupportedFileError, _resize_long, video_rotation

    t0 = time.perf_counter()
    rotation = video_rotation(video)
    rotate = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(
        rotation
    )

    def open_video() -> cv2.VideoCapture:
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise UnsupportedFileError(f"video açılamadı: {video.name}")
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)  # döndürmeyi biz uygularız (io.py ile aynı)
        return cap

    cap = open_video()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(fps * 20)
    stride = max(1, -(-total // (target * SCAN_CANDIDATES_PER_FRAME)))
    cands: list[Candidate] = []
    index = 0
    try:
        while cap.grab():
            if index % stride == 0:
                ok, bgr = cap.retrieve()
                if ok:
                    small = _resize_long(bgr, SCAN_POSE_EDGE)
                    if rotate is not None:
                        small = cv2.rotate(small, rotate)
                    yaw, pitch, sharp = _candidate_scores(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                    cands.append(Candidate(index, index / fps, yaw, pitch, sharp))
            index += 1
            if time.perf_counter() - t0 > deadline_s:
                log.warning("tarama karesi seçimi süre sınırında kesildi (%d. kare)", index)
                break
    finally:
        cap.release()
    decoded = index
    t_scan = time.perf_counter() - t0

    picked = select_frames(cands, target)
    yaw, pitch = _fill_angles(cands)
    wanted = {cands[i].index: i for i in picked}
    images = Path(out_dir) / "images"
    images.mkdir(parents=True, exist_ok=True)
    frames: list[ScanFrame] = []
    cap = open_video()
    index = 0
    last = max(wanted) if wanted else -1
    try:
        while index <= last and cap.grab():
            if index in wanted:
                ok, bgr = cap.retrieve()
                if ok:
                    if rotate is not None:
                        bgr = cv2.rotate(bgr, rotate)
                    name = f"frame_{index:05d}.jpg"
                    cv2.imwrite(str(images / name), bgr, [cv2.IMWRITE_JPEG_QUALITY, SCAN_JPEG_QUALITY])
                    i = wanted[index]
                    c = cands[i]
                    frames.append(
                        ScanFrame(
                            c.index, c.t, float(yaw[i]), float(pitch[i]), c.sharpness, c.yaw is not None, name
                        )
                    )
            index += 1
    finally:
        cap.release()

    summary = {
        "video_frames": decoded,
        "candidates": len(cands),
        "stride": stride,
        "selected": len(frames),
        "yaw_range": [round(float(yaw.min()), 1), round(float(yaw.max()), 1)] if len(cands) else None,
        "faces": int(sum(f.face for f in frames)),
        "seconds": {"candidates": round(t_scan, 2), "total": round(time.perf_counter() - t0, 2)},
        "frames": [asdict(f) for f in frames],
    }
    (Path(out_dir) / "frames.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log.info(
        "tarama kareleri: %d aday (her %d. kare) → %d kare, yaw %s, yüz %d, %.1f sn",
        len(cands),
        stride,
        len(frames),
        summary["yaw_range"],
        summary["faces"],
        summary["seconds"]["total"],
    )
    return frames
