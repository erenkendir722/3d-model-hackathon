"""Tarama kareleri için kafa ve boyun maskeleri (Faz 2.3). Sahip: Eren.

Maske, doku pişirmesindeki ön planla aynı tanımdır (texture/projection.texture_foreground): saç ve yüz/vücut
derisi, içi doldurulmuş; kıyafet, aksesuar ve arka plan dışarıda. Kare SCAN_MASK_EDGE uzun kenarına küçültülüp
bölütlenir (segmentation.segment), maske tam çözünürlüğe büyütülür.

Maskeler yalnız yoğun yüzeyde kullanılır (plan 2.4): kişi sabitken arka plan kamera pozunu bulmaya yardım eder.
COLMAP adlandırması: `images/frame_00012.jpg` için `masks/frame_00012.jpg.png`; 0 = dışarıda.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SCAN_MASK_EDGE = 1280  # bölütleme bu uzun kenarda (akışın fotoğraf çözünürlüğüne yakın)
SCAN_MASK_MIN_FRAC = 0.01  # maske karenin bundan azını kaplıyorsa kafa bulunamadı sayılır


def head_mask(rgb: np.ndarray) -> np.ndarray | None:
    """(H, W) bool kafa ve boyun maskesi; bölütleme kişi bulamazsa None."""
    import cv2

    from app.pipeline.io import _resize_long
    from app.pipeline.segmentation import segment
    from app.pipeline.texture.projection import texture_foreground

    small = _resize_long(rgb, SCAN_MASK_EDGE)
    fg = texture_foreground(segment(small))
    if fg is None or fg.mean() < SCAN_MASK_MIN_FRAC:
        return None
    h, w = rgb.shape[:2]
    if fg.shape != (h, w):
        fg = cv2.resize(fg.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_LINEAR) >= 128
    return fg


def write_scan_masks(out_dir: Path) -> dict[str, float | int]:
    """out_dir/images/*.jpg için out_dir/masks/<ad>.png yazar. Kafa bulunamayan karenin maskesi yazılmaz
    (COLMAP o kareyi maskesiz kullanmaz; yoğun yüzey çağıranı bu kareleri dışarıda bırakır). Döner: özet."""
    import cv2

    images = sorted((Path(out_dir) / "images").glob("*.jpg"))
    masks = Path(out_dir) / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    cover: list[float] = []
    missing = 0
    for path in images:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            missing += 1
            continue
        try:
            mask = head_mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        except Exception:  # tek karenin bölütleme hatası taramayı durdurmaz
            log.warning("tarama maskesi çıkarılamadı: %s", path.name, exc_info=True)
            mask = None
        if mask is None:
            missing += 1
            continue
        cv2.imwrite(str(masks / f"{path.name}.png"), mask.astype(np.uint8) * 255)
        cover.append(float(mask.mean()))
    summary: dict[str, float | int] = {
        "frames": len(images),
        "masked": len(cover),
        "missing": missing,
        "cover_median": round(float(np.median(cover)), 4) if cover else 0.0,
    }
    log.info("tarama maskeleri: %s", summary)
    return summary
