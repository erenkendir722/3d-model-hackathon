"""Kişi / saç / ten maskesi: MediaPipe Image Segmenter + isteğe bağlı YOLO-seg. Sahip: Ayhan.

Plan:
    segment(image_rgb) -> Masks(person, hair, face_skin, ...)
Kullanıldığı yerler: profil silüeti (nose_refine), doku ağırlıkları (texture), alın/gözlük/burun kontrolleri (quality).
MediaPipe selfie_multiclass_256x256 sınıfları:
    0: background, 1: hair, 2: body-skin, 3: face-skin, 4: clothes, 5: others (accessories)
YOLO-seg (assets/weights/best_seg.pt varsa ve BURUN_ENABLE_CLASSIFIERS=true ise):
    0: skin, 1: nose, 2: eyebrow, 3: eye, 4: lip, 5: hair_hat, 6: eyeglasses
    Eğitim etiketi CelebAMask-HQ: `skin` yalnız yüz derisidir. Kulak, boyun, küpe, kolye ve giysi hiçbir
    sınıfa eşlenmedi (arka plan). Bu yüzden YOLO'lu `face_skin` kulağı ve boynu içermez; o bölgeler için
    MediaPipe'ın `mp_face_skin` / `body_skin` maskeleri kullanılır (ml/finalize_yolo_sets.py).
"""

import logging
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from app.config import get_settings

log = logging.getLogger(__name__)

_MP_LOCK = threading.Lock()
_YOLO_LOCK = threading.Lock()


@dataclass
class Masks:
    """Görüntü boyutunda (H, W) bool maskeler ve isteğe bağlı YOLO-seg sınıf güvenleri."""

    person: np.ndarray              # (H, W) bool: tüm kişi silüeti (profil konturu için)
    hair: np.ndarray                # (H, W) bool: saç / şapka
    face_skin: np.ndarray           # (H, W) bool: dokuya girecek yüz derisi (+ burun/kaş/göz/dudak)
    nose: np.ndarray | None = None  # (H, W) bool: yalnız YOLO-seg yüklüyse
    eyebrow: np.ndarray | None = None
    eye: np.ndarray | None = None
    lip: np.ndarray | None = None
    eyeglasses: np.ndarray | None = None
    yolo_confs: dict[int, float] = field(default_factory=dict)
    has_yolo: bool = False
    mp_face_skin: np.ndarray | None = None  # (H, W) bool: MediaPipe face-skin (YOLO'dan bağımsız)
    body_skin: np.ndarray | None = None     # (H, W) bool: MediaPipe body-skin (boyun vb.)
    clothes: np.ndarray | None = None       # (H, W) bool: MediaPipe giysi (yaka silüete karışabilir)


@lru_cache(maxsize=1)
def _get_mp_segmenter() -> Any:
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model_path = get_settings().assets_dir / "mediapipe" / "selfie_multiclass_256x256.tflite"
    if not model_path.is_file():
        raise FileNotFoundError(f"MediaPipe segmenter bulunamadı: {model_path} ('make models' çalıştırın)")

    opts = mp_vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        output_category_mask=True,
        output_confidence_masks=False,
    )
    return mp_vision.ImageSegmenter.create_from_options(opts)


@lru_cache(maxsize=1)
def _get_yolo_seg() -> Any | None:
    """assets/weights/best_seg.pt mevcutsa ve sınıflandırıcılar açıksa YOLO modelini yükler."""
    settings = get_settings()
    if not settings.enable_classifiers:
        return None
    weights = settings.assets_dir / "weights" / "best_seg.pt"
    if not weights.is_file():
        return None
    try:
        from ultralytics import YOLO

        return YOLO(str(weights))
    except Exception:
        log.exception("YOLO-seg yüklenemedi, MediaPipe maskesiyle devam ediliyor")
        return None


def warmup() -> None:
    """Sunucu açılışında MediaPipe segmenter'ı ve (varsa) YOLO-seg'i belleğe alıp küçük görüntüyle ısıtır."""
    try:
        segment(np.zeros((128, 128, 3), dtype=np.uint8), use_yolo=True)
    except Exception:
        log.exception("segmentasyon ısınması başarısız")


def _run_yolo_seg(image_rgb: np.ndarray) -> tuple[dict[int, np.ndarray], dict[int, float]] | None:
    model = _get_yolo_seg()
    if model is None:
        return None

    import cv2

    h, w = image_rgb.shape[:2]
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    with _YOLO_LOCK:
        results = model.predict(bgr, imgsz=512, conf=0.20, verbose=False)
    if not results or results[0].masks is None or results[0].boxes is None:
        return {}, {}

    r0 = results[0]
    cls_arr = r0.boxes.cls.detach().cpu().numpy().astype(int)
    conf_arr = r0.boxes.conf.detach().cpu().numpy().astype(float)
    mask_data = r0.masks.data.detach().cpu().numpy()  # (N, Hm, Wm)

    by_cls: dict[int, np.ndarray] = {}
    max_conf: dict[int, float] = {}
    for m_small, cid, cf in zip(mask_data, cls_arr, conf_arr, strict=False):
        m_up = cv2.resize(m_small, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
        by_cls[cid] = (by_cls[cid] | m_up) if cid in by_cls else m_up
        if cf > max_conf.get(cid, 0.0):
            max_conf[cid] = float(cf)
    return by_cls, max_conf


def segment(image_rgb: np.ndarray, use_yolo: bool = True) -> Masks:
    """RGB görüntüden kişi silüeti, saç ve saf yüz dokusu maskelerini çıkarır."""
    import mediapipe as mp

    h, w = image_rgb.shape[:2]
    rgb_contig = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contig)

    with _MP_LOCK:
        seg = _get_mp_segmenter()
        res = seg.segment(mp_img)

    cat = np.asarray(res.category_mask.numpy_view(), dtype=np.uint8)
    if cat.ndim == 3:
        cat = cat[:, :, 0]
    if cat.shape[:2] != (h, w):
        import cv2

        cat = cv2.resize(cat, (w, h), interpolation=cv2.INTER_NEAREST)

    person = cat > 0
    mp_hair = cat == 1
    mp_body_skin = cat == 2
    mp_face_skin = cat == 3
    mp_clothes = cat == 4

    if use_yolo:
        yolo_out = _run_yolo_seg(image_rgb)
        if yolo_out is not None:
            by_cls, confs = yolo_out
            z = np.zeros((h, w), dtype=bool)
            y_skin = by_cls.get(0, z)
            y_nose = by_cls.get(1, z)
            y_brow = by_cls.get(2, z)
            y_eye = by_cls.get(3, z)
            y_lip = by_cls.get(4, z)
            y_hair = by_cls.get(5, z)
            y_glasses = by_cls.get(6, z)
            combined_face = y_skin | y_nose | y_brow | y_eye | y_lip
            # Gözlük ve saç piksellerini ten dokusundan kesin olarak çıkar
            clean_face = combined_face & (~y_hair) & (~y_glasses)
            if clean_face.sum() > 200:
                return Masks(
                    person=person | combined_face | y_hair,
                    hair=mp_hair | y_hair,
                    face_skin=clean_face,
                    nose=y_nose,
                    eyebrow=y_brow,
                    eye=y_eye,
                    lip=y_lip,
                    eyeglasses=y_glasses,
                    yolo_confs=confs,
                    has_yolo=True,
                    mp_face_skin=mp_face_skin,
                    body_skin=mp_body_skin,
                    clothes=mp_clothes,
                )

    return Masks(
        person=person,
        hair=mp_hair,
        face_skin=mp_face_skin,
        has_yolo=False,
        mp_face_skin=mp_face_skin,
        body_skin=mp_body_skin,
        clothes=mp_clothes,
    )
