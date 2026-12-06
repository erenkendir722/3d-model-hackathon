"""Girdi okuma ve hazırlama. Sahip: Eren.

load_image(source) -> LoadedImage
    EXIF yönünü uygular, HEIC'i (pi-heif kuruluysa) açar, uzun kenarı ~1600 px'e küçültür,
    EXIF'ten 35 mm eşdeğer odak uzaklığını okur (yoksa None).
extract_video_frames(path, max_frames=24, deadline_s=60) -> list[VideoFrame]
    OpenCV (FFmpeg) ile çözer; zaman eksenini max_frames dilime böler, her dilimden en net kareyi
    (Laplacian varyansı) uzun kenar 1280 px olarak döndürür. Açıya (yaw) göre seçim landmarks'tan sonra.
    Döndürme: OpenCV'nin FFmpeg okuyucusu telefon videolarındaki döndürmeyi görmüyor (cv2 5.1 /
    FFmpeg 8); açı MP4/MOV 'tkhd' matrisinden okunup elle uygulanır → her platformda aynı sonuç.
"""

import io
import math
import struct
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

LONG_EDGE = 1600
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v"}

_EXIF_IFD = 0x8769
_FOCAL_35MM = 0xA405


class UnsupportedFileError(ValueError):
    """Dosya görüntü olarak açılamadı (UNSUPPORTED_FILE)."""


@dataclass
class LoadedImage:
    rgb: np.ndarray  # (H, W, 3) uint8, EXIF'e göre döndürülmüş ve küçültülmüş
    focal_35mm: float | None  # EXIF FocalLengthIn35mmFilm; intrinsics başlangıcı için
    original_size: tuple[int, int]  # (genişlik, yükseklik), döndürme sonrası, küçültme öncesi


@lru_cache
def _heif_available() -> bool:
    try:
        from pi_heif import register_heif_opener
    except ImportError:
        return False
    register_heif_opener()
    return True


def _open(source: Path | bytes) -> Image.Image:
    _heif_available()
    try:
        img = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UnsupportedFileError(str(exc)) from exc
    return img


def _focal_35mm(img: Image.Image) -> float | None:
    try:
        value = img.getexif().get_ifd(_EXIF_IFD).get(_FOCAL_35MM)
        return float(value) if value else None
    except Exception:  # noqa: BLE001 — bozuk EXIF akışı durdurmamalı
        return None


def load_image(source: Path | bytes, long_edge: int = LONG_EDGE) -> LoadedImage:
    img = _open(source)
    focal = _focal_35mm(img)
    img = ImageOps.exif_transpose(img).convert("RGB")
    original_size = img.size
    if max(img.size) > long_edge:
        scale = long_edge / max(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    return LoadedImage(rgb=np.asarray(img, dtype=np.uint8), focal_35mm=focal, original_size=original_size)


def is_readable_image(data: bytes) -> bool:
    """Ucuz kontrol: yalnız başlığa bakar (çözmez). /reconstruct'ta 400 kararı için."""
    _heif_available()
    try:
        with Image.open(io.BytesIO(data)) as img:
            return img.format is not None
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def is_video(filename: str | None) -> bool:
    return Path(filename or "").suffix.lower() in VIDEO_SUFFIXES


# ---------------------------------------------------------------- video

VIDEO_LONG_EDGE = 1280
# Varsayılanlar; orkestratör BURUN_VIDEO_MAX_FRAMES ve BURUN_VIDEO_DEADLINE_S ayarlarını geçirir (config.py).
VIDEO_MAX_FRAMES = 24  # yaw kutuları (multiview_fit) için aday; her biri MediaPipe'tan geçer
# Çözme üst sınırı. Dilimler videonun tamamına göre dağıtılır; kesilirse dönüşün sonu (bir taraf) kaybolur.
# 6 sn'de 4K60 20 sn videonun yalnız ~%58'i çözülüyordu (sentetik H.264, M serisi CPU).
VIDEO_DEADLINE_S = 60.0
_CANDIDATES_PER_SLICE = 4  # dilim başına netliği ölçülen kare sayısı
_SHARPNESS_EDGE = 480  # netlik bu boyutta ölçülür (çözünürlükten bağımsız karşılaştırma)


@dataclass
class VideoFrame:
    rgb: np.ndarray  # (H, W, 3) uint8, döndürülmüş, uzun kenar ≤ VIDEO_LONG_EDGE
    index: int  # videodaki kare numarası
    t: float  # saniye
    sharpness: float  # Laplacian varyansı (yüksek = net)


def _boxes(buf: bytes, start: int = 0, end: int | None = None):
    """ISO-BMFF kutuları: (tür, içerik başı, içerik sonu)."""
    end = len(buf) if end is None else end
    pos = start
    while pos + 8 <= end:
        size, kind = struct.unpack_from(">I4s", buf, pos)
        header = 8
        if size == 1:
            size, header = struct.unpack_from(">Q", buf, pos + 8)[0], 16
        elif size == 0:
            size = end - pos
        if size < header:
            return
        yield kind, pos + header, min(pos + size, end)
        pos += size


def _read_moov(path: Path) -> bytes | None:
    with path.open("rb") as fh:
        while True:
            head = fh.read(8)
            if len(head) < 8:
                return None
            size, kind = struct.unpack(">I4s", head)
            header = 8
            if size == 1:
                size, header = struct.unpack(">Q", fh.read(8))[0], 16
            if kind == b"moov":
                return fh.read(size - header) if size else fh.read()
            if size == 0:
                return None
            fh.seek(size - header, 1)


def video_rotation(path: Path) -> int:
    """Video izinin görüntüleme döndürmesi, saat yönünde derece: 0, 90, 180 ya da 270."""
    try:
        moov = _read_moov(path)
        if not moov:
            return 0
        for kind, s0, s1 in _boxes(moov):
            if kind != b"trak":
                continue
            tkhd = handler = None
            for k, c0, c1 in _boxes(moov, s0, s1):
                if k == b"tkhd":
                    tkhd = moov[c0:c1]
                elif k == b"mdia":
                    for k2, d0, _ in _boxes(moov, c0, c1):
                        if k2 == b"hdlr":
                            handler = moov[d0 + 8 : d0 + 12]
            if handler == b"vide" and tkhd:
                offset = 52 if tkhd[0] == 1 else 40  # sürüm 1: 64 bit zaman alanları
                a, b = struct.unpack_from(">ii", tkhd, offset)
                return round(math.degrees(math.atan2(b, a)) / 90) * 90 % 360
    except (OSError, struct.error, ValueError, IndexError):
        pass
    return 0


def _sharpness(bgr_small: np.ndarray) -> float:
    import cv2

    gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def _resize_long(img: np.ndarray, long_edge: int) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    if max(h, w) <= long_edge:
        return img
    s = long_edge / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def extract_video_frames(
    path: Path,
    max_frames: int = VIDEO_MAX_FRAMES,
    long_edge: int = VIDEO_LONG_EDGE,
    deadline_s: float = VIDEO_DEADLINE_S,
) -> list[VideoFrame]:
    import cv2

    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise UnsupportedFileError(f"video açılamadı: {path.name}")
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)  # döndürmeyi biz uygularız (okuyucular arası tutarsız)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:  # süre bilinmiyorsa ~20 sn varsay
            total = int(fps * 20)
        stride = max(1, total // (max_frames * _CANDIDATES_PER_SLICE))
        best: dict[int, tuple[float, int, np.ndarray]] = {}
        t0 = time.perf_counter()
        index = 0
        while cap.grab():  # grab çözer ama renk dönüştürmez; retrieve yalnız aday karelerde
            if index % stride == 0:
                ok, bgr = cap.retrieve()
                if ok:
                    frame = _resize_long(bgr, long_edge)
                    score = _sharpness(_resize_long(frame, _SHARPNESS_EDGE))
                    slot = min(max_frames - 1, index * max_frames // total)
                    if slot not in best or score > best[slot][0]:
                        best[slot] = (score, index, frame)
            index += 1
            if time.perf_counter() - t0 > deadline_s:
                break
    finally:
        cap.release()

    rotation = video_rotation(path)
    rotate = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(
        rotation
    )
    frames = []
    for slot in sorted(best):
        score, idx, bgr = best[slot]
        if rotate is not None:
            bgr = cv2.rotate(bgr, rotate)
        frames.append(
            VideoFrame(rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), index=idx, t=idx / fps, sharpness=score)
        )
    return frames
