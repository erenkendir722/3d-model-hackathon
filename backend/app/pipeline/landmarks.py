"""Yüz noktaları: MediaPipe Face Landmarker (478 nokta + blendshape + baş pozu). Sahip: Ayhan.

Plan:
    detect(image_rgb) -> FaceObservation | None
        landmarks_px (478, 2), landmarks_3d (478, 3), blendshapes (dict),
        yaw / pitch / roll (derece; yaw + = kamera kişinin sağında), face_bbox, face_count
Model dosyası: assets/mediapipe/face_landmarker.task (make models).
"""

import logging
import math
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from app.api.schemas import PhotoSlot
from app.config import get_settings

log = logging.getLogger(__name__)

_LOCK = threading.Lock()

# MediaPipe 478 topolojisinde sol ve sağ iris çevre noktaları (11.7 mm metrik kalibrasyon için)
_LEFT_IRIS_RING = (469, 470, 471, 472)
_RIGHT_IRIS_RING = (474, 475, 476, 477)

# Rinoplasti ve hizalama için kilit MediaPipe nokta indeksleri
MP_LANDMARK_INDICES: dict[str, int] = {
    "glabella": 9,
    "nasion": 168,
    "rhinion": 6,
    "dorsum_mid": 197,
    "supratip": 195,
    "pronasale": 4,
    "infratip": 1,
    "subnasale": 2,
    "labrale_superius": 0,
    "alare_right": 98,       # görüntüde sol, kişinin sağ kanat tabanı (-X)
    "alare_left": 327,       # görüntüde sağ, kişinin sol kanat tabanı (+X)
    "alar_flare_right": 129,
    "alar_flare_left": 358,
    "nostril_right": 79,
    "nostril_left": 309,
    "eye_outer_right": 33,
    "eye_inner_right": 133,
    "eye_inner_left": 362,
    "eye_outer_left": 263,
    "mouth_right": 61,
    "mouth_left": 291,
    "chin": 152,
}


@dataclass
class FaceObservation:
    """Tek bir görünümdeki yüz gözlemi."""

    landmarks_px: np.ndarray  # (478, 2) float32, piksel koordinatları (x, y)
    landmarks_3d: np.ndarray  # (478, 3) float32, normalize/metrik 3D noktalar
    blendshapes: dict[str, float] = field(default_factory=dict)
    yaw: float = 0.0    # derece; + = kamera kişinin sağında (burun görüntüde sağa bakar)
    pitch: float = 0.0  # derece; + = baş öne eğik / kamera yukarıdan bakıyor
    roll: float = 0.0   # derece; göz hattı eğimi
    face_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # (x1, y1, x2, y2) px
    face_count: int = 1
    iris_diameter_px: float | None = None  # iki gözden büyüğü (geriye uyum)
    # (kişinin sağ gözü, kişinin sol gözü) iris çapı, px. Oturtma her gözü kendi derinliğiyle karşılaştırır.
    iris_diameters_px: tuple[float | None, float | None] = (None, None)
    transform_matrix: np.ndarray | None = None  # (4, 4) float32, MediaPipe yüz->kamera matrisi
    source: str = "mediapipe"  # mediapipe | yolo_pose | silhouette
    # (478,) bool: hangi noktalar gerçekten ölçüldü. None = hepsi (MediaPipe). YOLO-pose yalnız 18 nokta verir;
    # geçersiz noktaların landmarks_px değeri NaN'dır, kullanan kod bu maskeyle süzmelidir.
    valid: np.ndarray | None = None


# YOLO-pose (assets/weights/best_pose.pt) 18 burun/yüz noktasının MediaPipe karşılıkları (ml/build_rhinoplasty_18kpt_pose.py)
POSE_MP_INDICES: tuple[int, ...] = (168, 6, 197, 195, 4, 1, 2, 98, 327, 129, 358, 79, 309, 33, 263, 61, 291, 152)
PROFILE_SLOTS: tuple[str, ...] = ("right90", "left90")  # YOLO-pose yedeğinin denendiği alanlar
POSE_FALLBACK_YAW = 80.0  # YOLO-pose açı vermez; yalnız profilde kullanıldığı için yönü burun doğrultusundan alınır
# YOLO-pose görünürlük öğrenmedi, kameradan uzak taraftaki noktaları da uydurur; profilde bunlar 10-14 mm şaşar.
# Kişinin sağı / solu (kanat tabanı, kanat kavisi, burun deliği, göz dış köşesi, dudak köşesi)
POSE_PERSON_RIGHT_MP: tuple[int, ...] = (98, 129, 79, 33, 61)
POSE_PERSON_LEFT_MP: tuple[int, ...] = (327, 358, 309, 263, 291)


@lru_cache(maxsize=1)
def _get_landmarker() -> Any:
    """MediaPipe FaceLandmarker örneğini bir kez yükler (thread-safe kullanım için _LOCK ile çağrılır)."""
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model_path = get_settings().assets_dir / "mediapipe" / "face_landmarker.task"
    if not model_path.is_file():
        raise FileNotFoundError(f"MediaPipe model dosyası bulunamadı: {model_path} ('make models' çalıştırın)")

    opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=3,
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.35,
    )
    return mp_vision.FaceLandmarker.create_from_options(opts)


def _euler_from_mp_matrix(mat4: np.ndarray) -> tuple[float, float, float]:
    """MediaPipe 4x4 yüz dönüşüm matrisinden sözleşmeye uygun (yaw, pitch, roll) derece çıkarır.

    MediaPipe kamera çerçevesi: +X görüntüde sağa, +Y yukarı, +Z kameraya doğru.
    docs/conventions.md kuralı:
      - Yaw + : kamera kişinin sağında -> burun (+Z_kafa) görüntüde sağa (+X_cam) yönelir -> R[0, 2] > 0.
      - Pitch + : baş öne eğik -> burun aşağı (-Y_cam) yönelir -> R[1, 2] < 0.
    """
    r = np.asarray(mat4[:3, :3], dtype=np.float64)
    # Sütunları birim vektöre normalize et (ölçek faktörünü temizle)
    for col in range(3):
        norm = np.linalg.norm(r[:, col])
        if norm > 1e-9:
            r[:, col] /= norm

    yaw = math.degrees(math.atan2(float(r[0, 2]), float(r[2, 2])))
    sin_pitch = max(-1.0, min(1.0, -float(r[1, 2])))
    pitch = math.degrees(math.asin(sin_pitch))
    roll = math.degrees(math.atan2(float(r[1, 0]), float(r[0, 0])))
    return yaw, pitch, roll


def _estimate_iris_diameters_px(pts_px: np.ndarray, yaw_deg: float) -> tuple[float | None, float | None]:
    """(kişinin sağ gözü, sol gözü) YATAY iris çapı, px (yaw kosinüsüyle düzeltilmiş). MP 469-472 = kişinin sağı.

    11.7 mm yatay görünür iris çapıdır (MediaPipe'ın da kullandığı). Dikey çap kullanılmaz: üst kapak irisi
    örttüğü için MediaPipe halkasında dikey/yatay ≈ 0.92 (FEI + takım, ön görünüm); dikeyle ölçek %5-6 sapıyordu.
    """
    if len(pts_px) < 478:
        return None, None
    cos_yaw = max(math.cos(math.radians(min(abs(yaw_deg), 65.0))), 0.42)
    out: list[float | None] = []
    for ring in (_LEFT_IRIS_RING, _RIGHT_IRIS_RING):
        ring_pts = pts_px[list(ring)]
        d_horiz = float(np.linalg.norm(ring_pts[0] - ring_pts[2])) / cos_yaw
        out.append(d_horiz if d_horiz > 2.0 else None)
    return out[0], out[1]


def _estimate_iris_diameter_px(pts_px: np.ndarray, yaw_deg: float) -> float | None:
    """Görünür irislerden büyüğü, px (geriye uyum; oturtma `iris_diameters_px` kullanır)."""
    diams = [d for d in _estimate_iris_diameters_px(pts_px, yaw_deg) if d is not None]
    return float(max(diams)) if diams else None


def classify_view(yaw: float, pitch: float = 0.0) -> PhotoSlot:
    """Ölçülen yaw açısından en yakın fotoğraf alanını (slot) tahmin eder."""
    del pitch
    if abs(yaw) <= 20.0:
        return "front"
    # MediaPipe profile yaklaştıkça açıyı küçük okur (FEI 90° medyan ~50°, takım 51-69°; 45° hepsi <44°)
    if yaw > 0:
        return "right90" if yaw >= 50.0 else "right45"
    return "left90" if yaw <= -50.0 else "left45"


@lru_cache(maxsize=1)
def _get_yolo_pose() -> Any | None:
    """assets/weights/best_pose.pt varsa ve YOLO bileşenleri açıksa (AGPL) pose modelini yükler."""
    settings = get_settings()
    weights = settings.assets_dir / "weights" / "best_pose.pt"
    if not settings.enable_classifiers or not weights.is_file():
        return None
    try:
        from ultralytics import YOLO

        return YOLO(str(weights))
    except Exception:
        log.exception("YOLO-pose yüklenemedi, profil yedeği kapalı")
        return None


def detect_pose_fallback(image_rgb: np.ndarray) -> FaceObservation | None:
    """YOLO-pose ile 18 burun/yüz noktası (MediaPipe indeksleriyle). MediaPipe'ın yüz bulamadığı profiller için.

    Dönen gözlemde yalnız POSE_MP_INDICES'in kameraya bakan taraftakiler geçerlidir (valid maskesi);
    yaw, burun doğrultusundan ±80° atanır.
    """
    model = _get_yolo_pose()
    if model is None or image_rgb is None or image_rgb.ndim != 3:
        return None
    with _LOCK:
        res = model.predict(np.ascontiguousarray(image_rgb[:, :, ::-1]), imgsz=512, conf=0.25, verbose=False)[0]
    if res.keypoints is None or len(res.boxes) == 0:
        return None
    best = int(res.boxes.conf.argmax())
    kxy = res.keypoints.xy[best].cpu().numpy().astype(np.float32)  # (18, 2)
    if kxy.shape != (len(POSE_MP_INDICES), 2) or not np.isfinite(kxy).all():
        return None
    # Burun ucu, burun kökü-menton hattının sağındaysa burun görüntüde sağa bakar: kamera kişinin sağında (yaw +)
    side = float(kxy[4, 0] - 0.5 * (kxy[0, 0] + kxy[17, 0]))
    landmarks_px = np.full((478, 2), np.nan, dtype=np.float32)
    landmarks_px[list(POSE_MP_INDICES)] = kxy
    valid = np.zeros(478, dtype=bool)
    valid[list(POSE_MP_INDICES)] = True
    # Uzak taraf görünmez: kamera kişinin sağındaysa sol taraf noktaları hedef olmaz (ve tersi)
    hidden = list(POSE_PERSON_LEFT_MP if side >= 0 else POSE_PERSON_RIGHT_MP)
    valid[hidden] = False
    landmarks_px[hidden] = np.nan
    x1, y1, x2, y2 = (float(c) for c in res.boxes.xyxy[best].cpu().numpy())
    return FaceObservation(
        landmarks_px=landmarks_px,
        landmarks_3d=np.zeros((478, 3), dtype=np.float32),
        yaw=POSE_FALLBACK_YAW if side >= 0 else -POSE_FALLBACK_YAW,
        face_bbox=(x1, y1, x2, y2),
        face_count=int((res.boxes.conf > 0.5).sum()) or 1,
        source="yolo_pose",
        valid=valid,
    )


def detect_with_fallback(image_rgb: np.ndarray, slot: str | None = None) -> FaceObservation | None:
    """Önce MediaPipe; yüz bulamazsa (çoğunlukla gerçek profil) YOLO-pose'un 18 noktası. Orkestratör ve oturtma
    bunu kullanır.

    YOLO-pose yedeği yalnız profil alanlarında ya da alan bilinmiyorsa (`slot=None`) denenir: yaw'ı ±80° atar ve
    uzak taraf noktalarını atar, ön/45° fotoğrafta sahte bir profil gözlemi olurdu.
    """
    obs = detect(image_rgb)
    if obs is not None or (slot is not None and slot not in PROFILE_SLOTS):
        return obs
    try:
        return detect_pose_fallback(image_rgb)
    except Exception:
        log.exception("YOLO-pose yedeği başarısız")
        return None


def warmup() -> None:
    """Sunucu açılışında modelleri (MediaPipe + varsa YOLO-pose) belleğe alır ve küçük boş görüntüyle ısıtır."""
    dummy = np.zeros((128, 128, 3), dtype=np.uint8)
    try:
        detect(dummy)
        detect_pose_fallback(dummy)
    except Exception:
        log.exception("landmarks ısınması başarısız")


def detect(image_rgb: np.ndarray) -> FaceObservation | None:
    """RGB görüntüde yüz noktalarını, blendshape'leri ve (yaw, pitch, roll) açılarını bulur.

    Birden fazla yüz varsa en büyük yüzü seçer ve `face_count` alanına toplam sayıyı yazar.
    Yüz bulunamazsa `None` döndürür.
    """
    if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        return None

    import mediapipe as mp

    h, w = image_rgb.shape[:2]
    if h < 16 or w < 16:
        return None

    rgb_contig = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contig)

    with _LOCK:
        landmarker = _get_landmarker()
        res = landmarker.detect(mp_img)

    if not res.face_landmarks:
        return None

    face_count = len(res.face_landmarks)

    # Birden fazla yüz varsa piksel kutu alanı en büyük olanı seç (PLAN.md §3)
    best_idx = 0
    best_area = -1.0
    bboxes: list[tuple[float, float, float, float]] = []
    for idx, lms in enumerate(res.face_landmarks):
        xs = [p.x * w for p in lms]
        ys = [p.y * h for p in lms]
        x1, y1, x2, y2 = float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))
        bboxes.append((x1, y1, x2, y2))
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area > best_area:
            best_area = area
            best_idx = idx

    chosen_lms = res.face_landmarks[best_idx]
    landmarks_px = np.array([[p.x * w, p.y * h] for p in chosen_lms], dtype=np.float32)
    landmarks_3d = np.array([[p.x, -p.y, -p.z] for p in chosen_lms], dtype=np.float32)

    blendshapes: dict[str, float] = {}
    if res.face_blendshapes and best_idx < len(res.face_blendshapes):
        for cat in res.face_blendshapes[best_idx]:
            if cat.category_name:
                blendshapes[cat.category_name] = float(cat.score)

    mat4: np.ndarray | None = None
    if res.facial_transformation_matrixes and best_idx < len(res.facial_transformation_matrixes):
        mat4 = np.asarray(res.facial_transformation_matrixes[best_idx], dtype=np.float32)
        yaw, pitch, roll = _euler_from_mp_matrix(mat4)
    else:
        # Matris yoksa burun-yanak yatay oranından yaklaşık açı hesapla
        nose_x = float(landmarks_px[4, 0])
        right_cheek_x = float(landmarks_px[234, 0])
        left_cheek_x = float(landmarks_px[454, 0])
        mid_x = 0.5 * (right_cheek_x + left_cheek_x)
        half_w = max(0.5 * abs(left_cheek_x - right_cheek_x), 1.0)
        yaw = float(np.clip(((nose_x - mid_x) / half_w) * 55.0, -90.0, 90.0))
        pitch, roll = 0.0, 0.0

    iris_pair = _estimate_iris_diameters_px(landmarks_px, yaw)
    iris_px = max((d for d in iris_pair if d is not None), default=None)

    return FaceObservation(
        landmarks_px=landmarks_px,
        landmarks_3d=landmarks_3d,
        blendshapes=blendshapes,
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        face_bbox=bboxes[best_idx],
        face_count=face_count,
        iris_diameter_px=iris_px,
        iris_diameters_px=iris_pair,
        transform_matrix=mat4,
        source="mediapipe",
    )
