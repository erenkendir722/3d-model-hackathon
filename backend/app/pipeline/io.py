"""Girdi okuma ve hazırlama. Sahip: Eren.

load_image(source) -> LoadedImage
    EXIF yönünü uygular, HEIC'i (pi-heif kuruluysa) açar, uzun kenarı ~1600 px'e küçültür,
    EXIF'ten 35 mm eşdeğer odak uzaklığını okur (yoksa None).
extract_video_frames(path, max_frames=12) -> list[np.ndarray]
    TODO(Eren): PyAV ile ~720p çözer; yaw'a göre -80..+80° aralığından net kareleri seçer.
"""

import io
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

LONG_EDGE = 1600
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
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
