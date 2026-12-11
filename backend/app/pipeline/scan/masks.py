"""Tarama kareleri için kafa ve boyun maskeleri (Faz 2.3). Sahip: Eren.

Maske, doku pişirmesindeki ön planla aynı tanımdır (texture/projection.texture_foreground): saç ve yüz/vücut
derisi, içi doldurulmuş; kıyafet, aksesuar ve arka plan dışarıda. Kare SCAN_MASK_EDGE uzun kenarına küçültülüp
bölütlenir (segmentation.segment), maske tam çözünürlüğe büyütülür.

Maskeler yalnız yoğun yüzeyde kullanılır (plan 2.4): kişi sabitken arka plan kamera pozunu bulmaya yardım eder.
COLMAP adlandırması: `images/frame_00012.jpg` için `masks/frame_00012.jpg.png`; 0 = dışarıda.

Aynı bölütlemeden saç maskesi de yazılır (`masks_hair/`, aynı adlandırma): FLAME kaydı (2.7) saç noktalarını
kafa derisine uydurmaz, saç mesh'i (2.8) onlardan kurulur.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SCAN_MASK_EDGE = 1280  # bölütleme bu uzun kenarda (akışın fotoğraf çözünürlüğüne yakın)
SCAN_MASK_MIN_FRAC = 0.01  # maske karenin bundan azını kaplıyorsa kafa bulunamadı sayılır
HAIR_MASK_DIR = "masks_hair"


def _full_size(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    import cv2

    if mask.shape == (h, w):
        return mask
    return cv2.resize(mask.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_LINEAR) >= 128


def frame_masks(rgb: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Tam çözünürlükte (kafa ve boyun, saç) bool maskeleri; tek bölütleme. Kişi bulunamazsa ikisi de None.
    Saç maskesi kafa maskesinin içindedir: segmentation.segment'in saç sınıfı (MediaPipe ∪ YOLO) ve kaşlar (YOLO).
    Kaş kılı taramada derinin 1–3 mm önünde yüzey verir; FLAME'in modellediği deri altındadır."""
    from app.pipeline.io import _resize_long
    from app.pipeline.segmentation import segment
    from app.pipeline.texture.projection import texture_foreground

    small = _resize_long(rgb, SCAN_MASK_EDGE)
    seg = segment(small)
    fg = texture_foreground(seg)
    if fg is None or fg.mean() < SCAN_MASK_MIN_FRAC:
        return None, None
    h, w = rgb.shape[:2]
    hair = np.asarray(seg.hair, bool)
    if seg.eyebrow is not None and seg.eyebrow.shape == hair.shape:
        hair = hair | seg.eyebrow
    hair &= fg
    return _full_size(fg, h, w), _full_size(hair, h, w)


def head_mask(rgb: np.ndarray) -> np.ndarray | None:
    """(H, W) bool kafa ve boyun maskesi; bölütleme kişi bulamazsa None."""
    return frame_masks(rgb)[0]


def write_scan_masks(
    out_dir: Path, names: list[str] | None = None, hair_only: bool = False
) -> dict[str, float | int]:
    """out_dir/images/*.jpg (ya da yalnız `names`) için out_dir/masks/<ad>.png ve out_dir/masks_hair/<ad>.png
    yazar. Kafa bulunamayan karenin maskesi yazılmaz (COLMAP o kareyi maskesiz kullanmaz; yoğun yüzey çağıranı bu
    kareleri dışarıda bırakır). hair_only: var olan kafa maskelerine dokunulmaz, yalnız saç maskesi yazılır.
    Döner: özet."""
    import cv2

    root = Path(out_dir)
    images = (
        sorted((root / "images").glob("*.jpg"))
        if names is None
        else [root / "images" / n for n in sorted(names)]
    )
    masks, hair_dir = root / "masks", root / HAIR_MASK_DIR
    masks.mkdir(parents=True, exist_ok=True)
    hair_dir.mkdir(parents=True, exist_ok=True)
    cover: list[float] = []
    missing = 0
    for path in images:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            missing += 1
            continue
        try:
            mask, hair = frame_masks(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        except Exception:  # tek karenin bölütleme hatası taramayı durdurmaz
            log.warning("tarama maskesi çıkarılamadı: %s", path.name, exc_info=True)
            mask = hair = None
        if mask is None or hair is None:
            missing += 1
            continue
        if not hair_only:
            cv2.imwrite(str(masks / f"{path.name}.png"), mask.astype(np.uint8) * 255)
        cv2.imwrite(str(hair_dir / f"{path.name}.png"), hair.astype(np.uint8) * 255)
        cover.append(float(mask.mean()))
    summary: dict[str, float | int] = {
        "frames": len(images),
        "masked": len(cover),
        "missing": missing,
        "cover_median": round(float(np.median(cover)), 4) if cover else 0.0,
    }
    log.info("tarama maskeleri: %s", summary)
    return summary
