"""Fotoğraf uygunluk kontrolleri (F2). Sahip: Ayhan. Mesaj kodları: core/errors.py.

Plan:
    check(image_rgb, slot, observation, masks=None) -> ValidationResult / list[Issue]
        Hata (yükleme ekranında kırmızı uyarı; üretimi durdurmaz, akış yedek yola geçer. /reconstruct yalnız
        MISSING_PHOTO ve UNSUPPORTED_FILE için 400 döner):
            FACE_NOT_FOUND, MULTIPLE_FACES, WRONG_POSE (MediaPipe yaw'ı: ön |yaw| ≤ 18°, çapraz 15–68° doğru
            yönde, profil ≥ 40°), SWAPPED_SIDES
        Uyarı:
            BLURRY (yüz kırpıntısında Laplacian varyansı), BAD_LIGHTING (parlaklık, sol/sağ fark),
            FACE_TOO_SMALL (yüz yüksekliği < görüntünün %22'si ya da < 150 px), NOT_NEUTRAL (blendshape),
            GLASSES / FOREHEAD_COVERED / NOSE_OCCLUDED (YOLO-seg; yoksa MediaPipe saç maskesi yedeği)
"""

import logging
from dataclasses import dataclass, field

import numpy as np

from app.api.schemas import Issue, PhotoSlot
from app.config import get_settings
from app.core import errors
from app.pipeline.landmarks import FaceObservation, classify_view, detect, detect_pose_fallback
from app.pipeline.segmentation import Masks, segment

log = logging.getLogger(__name__)

# Eşikler (dev set üzerinde kalibre edildi: FEI 88 kişi 766 foto, axon, takım 4 kişi; 2026-12-05)
# Netlik: yüz 256 px'e normalize Laplace varyansı. FEI (640×480, yumuşak) medyan 21, telefon ~1000; yüz ölçeğinde
# σ=2 px Gauss bulanıklığı 3-12'ye iner. 10: FEI'de %1,5, takımda %0 yanlış alarm; σ=2 bulanığın %94-100'ü.
BLUR_MIN_LAPLACIAN = 10.0
MIN_LUMINANCE = 42.0
MAX_LUMINANCE = 228.0
MAX_LR_LIGHT_DIFF = 45.0
# Takım telefon fotoğraflarında yüz %26-28 (yüz 420+ px): uyarı gereksizdi. Asıl sorun düşük çözünürlüklü yüz.
MIN_FACE_HEIGHT_RATIO = 0.22
MIN_FACE_HEIGHT_PX = 150.0
# Poz pencereleri MediaPipe yaw'ıyla (derece). MediaPipe profile yaklaştıkça açıyı küçük okur: FEI 90° alanı
# medyan 50, takımın 90° fotoğrafları 51-69 (bulamazsa YOLO-pose ±80 verir); 45° alanı FEI medyan 25, takım 30-44.
FRONT_MAX_YAW = 18.0
OBLIQUE_YAW = (15.0, 68.0)
PROFILE_MIN_YAW = 40.0

# Blendshape ifade eşikleri
SMILE_MAX = 0.45
JAW_OPEN_MAX = 0.30
EYE_BLINK_MAX = 0.55

# Alın poligonunu çevreleyen MediaPipe indeksleri (kaş üstü -> saç çizgisi)
_FOREHEAD_RING = (103, 67, 109, 10, 338, 297, 332, 285, 336, 9, 107, 55)


@dataclass
class QualityReport:
    """Tek fotoğraf için açı tahmini ve uygunluk sorunları."""

    detected_view: PhotoSlot | None = None
    yaw: float | None = None
    pitch: float | None = None
    issues: list[Issue] = field(default_factory=list)


def _make_issue(code: str, fallback_msg: str) -> Issue:
    """core/errors.py içinde kod tanımlıysa oradan alır, henüz eklenmemişse (ör. NOSE_OCCLUDED) güvenli döner."""
    if code in errors.MESSAGES:
        return errors.issue(code)
    return Issue(code=code, severity="warning", message=fallback_msg)


def _check_pose(slot: PhotoSlot | None, yaw: float) -> list[Issue]:
    if slot is None:
        return []
    if slot == "front":
        return [_make_issue("WRONG_POSE", "")] if abs(yaw) > FRONT_MAX_YAW else []
    signed = yaw if slot in ("right45", "right90") else -yaw  # + = doğru taraf
    if slot in ("right45", "left45"):
        lo, hi = OBLIQUE_YAW
        if lo <= -signed <= hi:
            return [_make_issue("SWAPPED_SIDES", "")]
        if not (lo <= signed <= hi):
            return [_make_issue("WRONG_POSE", "")]
        return []
    if slot in ("right90", "left90"):
        if signed <= -PROFILE_MIN_YAW:
            return [_make_issue("SWAPPED_SIDES", "")]
        if signed < PROFILE_MIN_YAW:
            return [_make_issue("WRONG_POSE", "")]
    return []


def _check_blur_and_lighting(image_rgb: np.ndarray, obs: FaceObservation) -> list[Issue]:
    import cv2

    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = obs.face_bbox
    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
    ix2, iy2 = min(w, int(x2)), min(h, int(y2))
    if ix2 - ix1 < 24 or iy2 - iy1 < 24:
        return []

    found: list[Issue] = []
    crop_gray = cv2.cvtColor(image_rgb[iy1:iy2, ix1:ix2], cv2.COLOR_RGB2GRAY)
    # Çözünürlükten bağımsız netlik ölçümü için yüz kırpıntısını 256 px yüksekliğe normalize et
    scale = 256.0 / float(crop_gray.shape[0])
    norm_gray = cv2.resize(crop_gray, (max(16, round(crop_gray.shape[1] * scale)), 256))
    lap_var = float(cv2.Laplacian(norm_gray, cv2.CV_64F).var())
    if lap_var < BLUR_MIN_LAPLACIAN:
        found.append(_make_issue("BLURRY", ""))

    mean_lum = float(crop_gray.mean())
    bad_light = mean_lum < MIN_LUMINANCE or mean_lum > MAX_LUMINANCE
    if not bad_light and abs(obs.yaw) <= 20.0:
        mid_x = crop_gray.shape[1] // 2
        if mid_x > 8:
            lr_diff = abs(float(crop_gray[:, :mid_x].mean()) - float(crop_gray[:, mid_x:].mean()))
            if lr_diff > MAX_LR_LIGHT_DIFF:
                bad_light = True
    if bad_light:
        found.append(_make_issue("BAD_LIGHTING", ""))

    return found


def _check_expression(obs: FaceObservation) -> list[Issue]:
    bs = obs.blendshapes
    if not bs:
        return []
    smile = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
    jaw_open = bs.get("jawOpen", 0.0)
    blink = max(bs.get("eyeBlinkLeft", 0.0), bs.get("eyeBlinkRight", 0.0))
    if smile > SMILE_MAX or jaw_open > JAW_OPEN_MAX or blink > EYE_BLINK_MAX:
        return [_make_issue("NOT_NEUTRAL", "")]
    return []


def _check_occlusions(
    image_rgb: np.ndarray,
    slot: PhotoSlot | None,
    obs: FaceObservation,
    masks: Masks,
) -> list[Issue]:
    """Gözlük, alın kapalılığı ve NOSE_OCCLUDED kontrolleri (kalibre edilmiş eşiklerle)."""
    import cv2

    h, w = image_rgb.shape[:2]
    found: list[Issue] = []
    face_px = max(float(masks.face_skin.sum()), 1.0)

    # 1. Gözlük (YOLO-seg yüklüyse)
    if masks.has_yolo and masks.eyeglasses is not None:
        g_conf = masks.yolo_confs.get(6, 0.0)
        g_ratio = float(masks.eyeglasses.sum()) / face_px
        if g_conf >= 0.25 or g_ratio >= 0.008:
            found.append(_make_issue("GLASSES", "Gözlük algılandı. Gözlüksüz çekilmiş bir fotoğraf önerilir."))

    # 2. Alın kapalı (MediaPipe alın poligonunda saç/şapka oranı)
    if len(obs.landmarks_px) >= 340 and abs(obs.yaw) <= 55.0:
        fh_pts = np.round(obs.landmarks_px[list(_FOREHEAD_RING)]).astype(np.int32)
        fh_poly = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(fh_poly, fh_pts, 1)
        fh_area = float(fh_poly.sum())
        if fh_area > 50.0:
            hair_in_fh = float((masks.hair & (fh_poly > 0)).sum()) / fh_area
            if hair_in_fh > 0.42:
                found.append(_make_issue("FOREHEAD_COVERED", ""))

    # 3. Burun kapalı (NOSE_OCCLUDED): yalnız ön ve ±45° görünümlerde YOLO-seg ile (PLAN.md §3)
    eff_view = slot or classify_view(obs.yaw, obs.pitch)
    if masks.has_yolo and eff_view in {"front", "right45", "left45"} and masks.nose is not None:
        nose_m = masks.nose
        n_conf = masks.yolo_confs.get(1, 0.0)
        n_ratio = float(nose_m.sum()) / face_px
        occluded = False

        if n_conf < 0.45 or n_ratio < 0.022:
            occluded = True
        else:
            nose_u8 = nose_m.astype(np.uint8) * 255
            cnts, _ = cv2.findContours(nose_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_cnts = [c for c in cnts if cv2.contourArea(c) > 25.0]
            if len(valid_cnts) > 1:
                occluded = True
            elif len(valid_cnts) == 1:
                hull = cv2.convexHull(valid_cnts[0])
                solidity = float(cv2.contourArea(valid_cnts[0])) / max(float(cv2.contourArea(hull)), 1.0)
                if solidity < 0.62:
                    occluded = True

        # Alt burun ucu / kanatlar el ile kapatılmışsa burun-dudak arası boşluk büyür
        if (
            not occluded
            and nose_m.any()
            and masks.eye is not None
            and masks.eye.any()
            and masks.lip is not None
            and masks.lip.any()
        ):
            nose_bot = float(np.percentile(np.where(nose_m)[0], 98))
            lip_top = float(np.percentile(np.where(masks.lip)[0], 3))
            eye_y = float(np.median(np.where(masks.eye)[0]))
            if (lip_top - nose_bot) / max(lip_top - eye_y, 1.0) > 0.38:
                occluded = True

        if occluded:
            found.append(
                _make_issue(
                    "NOSE_OCCLUDED",
                    "Burun bölgesi kısmen kapalı görünüyor (el, maske ya da aksesuar). Burnun tamamen açık olduğu bir fotoğraf önerilir.",
                )
            )

    return found


def evaluate(
    image_rgb: np.ndarray,
    slot: PhotoSlot | None = None,
    observation: FaceObservation | None = None,
    masks: Masks | None = None,
) -> QualityReport:
    """Fotoğrafı denetler; açı tahminini ve F2 uyarı/hata listesini döndürür."""
    obs = observation if observation is not None else detect(image_rgb)
    seg_masks = masks

    # Profilde MediaPipe yüz bulamazsa YOLO-pose burun doğrultusu açıyı verir. (Kişi silüetinin sağ-sol
    # asimetrisiyle tahmin kaldırıldı: omuz ve saç yüzünden profili önden ayıramıyordu.)
    if obs is None and slot in {"right90", "left90", None}:
        try:
            obs = detect_pose_fallback(image_rgb)
        except Exception:
            log.exception("YOLO-pose profil yedeği başarısız")
    if obs is not None and obs.source != "mediapipe":
        # Yalnız 18 nokta var (diğerleri NaN): MediaPipe'a özgü göz/alın/ifade denetimleri yapılmaz
        return QualityReport(
            detected_view=classify_view(obs.yaw), yaw=round(obs.yaw, 2), pitch=0.0, issues=_check_pose(slot, obs.yaw)
        )
    if obs is None:
        return QualityReport(detected_view=slot, issues=[_make_issue("FACE_NOT_FOUND", "")])

    issues: list[Issue] = []
    if obs.face_count > 1:
        issues.append(_make_issue("MULTIPLE_FACES", ""))

    detected_view = classify_view(obs.yaw, obs.pitch)
    issues.extend(_check_pose(slot, obs.yaw))

    h = image_rgb.shape[0]
    face_h_px = obs.face_bbox[3] - obs.face_bbox[1]
    face_h_ratio = face_h_px / max(float(h), 1.0)
    if face_h_ratio < MIN_FACE_HEIGHT_RATIO or face_h_px < MIN_FACE_HEIGHT_PX:
        issues.append(_make_issue("FACE_TOO_SMALL", ""))

    issues.extend(_check_blur_and_lighting(image_rgb, obs))
    issues.extend(_check_expression(obs))

    if get_settings().enable_classifiers:
        try:
            seg_masks = seg_masks or segment(image_rgb, use_yolo=True)
            issues.extend(_check_occlusions(image_rgb, slot, obs, seg_masks))
        except Exception:
            log.exception("engel/segmentasyon kontrolü atlandı")

    return QualityReport(
        detected_view=slot or detected_view,
        yaw=round(obs.yaw, 2),
        pitch=round(obs.pitch, 2),
        issues=issues,
    )


def check(
    image_rgb: np.ndarray,
    slot: PhotoSlot | None = None,
    observation: FaceObservation | None = None,
    masks: Masks | None = None,
) -> list[Issue]:
    """Kısa imza: yalnız Issue listesini döndürür."""
    return evaluate(image_rgb, slot=slot, observation=observation, masks=masks).issues
