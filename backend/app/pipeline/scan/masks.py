"""Tarama kareleri için kafa ve boyun maskeleri (Faz 2.3). Sahip: Eren.

Maske, doku pişirmesindeki ön planla aynı tanımdır (texture/projection.texture_foreground): saç ve yüz/vücut
derisi, içi doldurulmuş; kıyafet, aksesuar ve arka plan dışarıda. Kare SCAN_MASK_EDGE uzun kenarına küçültülüp
bölütlenir (segmentation.segment), maske tam çözünürlüğe büyütülür. Bölütleme iki kez yapılır: baş kadrajı
doldurunca (kamera başın arkasında) kişi bulunamayabiliyor, çevresine pay eklenmiş kopyada bulunuyor.

Maskeler yalnız yoğun yüzeyde kullanılır (plan 2.4): kişi sabitken arka plan kamera pozunu bulmaya yardım eder.
COLMAP adlandırması: `images/frame_00012.jpg` için `masks/frame_00012.jpg.png`; 0 = dışarıda.

Aynı bölütlemeden saç maskesi de yazılır (`masks_hair/`, aynı adlandırma): saç katmanı (2.8) tarama noktalarını
onunla oylar.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SCAN_MASK_EDGE = 1280  # bölütleme bu uzun kenarda (akışın fotoğraf çözünürlüğüne yakın)
SCAN_MASK_MIN_FRAC = 0.01  # maske karenin bundan azını kaplıyorsa kafa bulunamadı sayılır
# İkinci bölütlemede karenin her yanına eklenen pay (uzun kenara oranı). Eren'in ikinci taramasında başın arkasından
# bakan 49 örnek karenin 3'ünde ilk maske çöküyordu (ön plan %1–19 yerine %55–64), tarama orada kopuyordu. Yüzlü 20
# karede dolgulu maske %5'ten fazla fark getirmedi.
SCAN_MASK_PAD = 0.5
HAIR_MASK_DIR = "masks_hair"


def _full_size(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    import cv2

    if mask.shape == (h, w):
        return mask
    return cv2.resize(mask.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_LINEAR) >= 128


def _head_and_hair(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Tek bölütlemeden (kafa ve boyun, saç) bool maskeleri; kişi yoksa None."""
    from app.pipeline.segmentation import segment
    from app.pipeline.texture.projection import texture_foreground

    seg = segment(rgb)
    fg = texture_foreground(seg)
    if fg is None:
        return None
    hair = np.asarray(seg.hair, bool)
    if seg.eyebrow is not None and seg.eyebrow.shape == hair.shape:
        hair = hair | seg.eyebrow
    return fg, hair & fg


def frame_masks(rgb: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Tam çözünürlükte (kafa ve boyun, saç) bool maskeleri: kare olduğu gibi ve çevresine pay eklenerek
    (SCAN_MASK_PAD) bölütlenir, iki sonucun birleşimi alınır. Kişi ikisinde de bulunamazsa ikisi de None.
    Saç maskesi kafa maskesinin içindedir: segmentation.segment'in saç sınıfı (MediaPipe ∪ YOLO) ve kaşlar (YOLO).
    Kaş kılı taramada derinin 1–3 mm önünde yüzey verir; FLAME'in modellediği deri altındadır."""
    import cv2

    from app.pipeline.io import _resize_long

    small = _resize_long(rgb, SCAN_MASK_EDGE)
    h, w = small.shape[:2]
    pad = round(SCAN_MASK_PAD * max(h, w))
    fill = [int(c) for c in np.median(small.reshape(-1, 3), axis=0)]
    padded = cv2.copyMakeBorder(small, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=fill)
    fg, hair = np.zeros((h, w), bool), np.zeros((h, w), bool)
    for image, at in ((small, 0), (padded, pad)):
        found = _head_and_hair(image)
        if found is not None:
            fg |= found[0][at : at + h, at : at + w]
            hair |= found[1][at : at + h, at : at + w]
    if fg.mean() < SCAN_MASK_MIN_FRAC:
        return None, None
    full_h, full_w = rgb.shape[:2]
    return _full_size(fg, full_h, full_w), _full_size(hair, full_h, full_w)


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
