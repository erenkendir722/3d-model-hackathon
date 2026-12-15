"""Profil biçimi (±90°): çene ve burnun bölümleri. Sahip: Eren.

docs/benzerlik_plani.md, Durum (15 Aralık: çene ve burun ölçüsü). Kontur ölçüsü (likeness.profile_errors) burun
bandında iki silüetin ortalama uzaklığıdır: burnun neresinde ayrıldıklarını söylemez. Çenenin ölçüsü yoktu.

Ön yol: silüetin dış konturu (cv2.findContours), glabelladan çene ucuna kısa yoldan. Gauss ile düzgünleştirilir,
SAMPLE_MM aralıkla örneklenir ve ince çıkıntıları kesilir (cut_spurs). Satır başına en öndeki piksel
(metrics.front_contour) kolumella ve çene altı gibi yataya yakın kısımları göremez; kontur görür. Fotoğrafın maskesi
önce görüntünün kenarına oturtulur (refine_silhouette); giysi maskeden çıkar.

Çene (chin_angle): çene–burun açısı ∠N'–Prn–Pg' (Powell–Humphreys'in nasomental açısı), model − foto. Noktalar
her silüette ayrı bulunur: ölçüm kamerasının düzlem içi hizası (kayma, dönme, ölçek) açıyı değiştirmez. Kamera
yalnız pencereleri (modelin noktalarının izdüşümü) ve ön yönü verir.
- Prn: burun penceresinde (nasion → subnasale) kameranın ön yönünde en öndeki nokta.
- N': glabelladan Prn'ye kirişten en geride olan nokta.
- B' ve Pg': çene penceresinde (alt dudağın altından çene ucunun CHIN_WINDOW_MM ötesine) Prn'den bakınca açının en
  küçük ve, B''den sonra, en büyük olduğu noktalar. Pg' Prn'den çeneye çekilen teğetin değdiği yerdir (Ricketts'in
  E çizgisi). Pg' pencerenin ucuna düşerse çene tepe yapmıyordur (çene altına giren yaka): ölçü yok.
- mm karşılığı: açı farkı × fotoğrafta |Prn–Pg'|; yalnız çene oynamışsa çenenin öne (+) kaymasıdır.
Açı çeneyle burnun dengesidir, çenenin tek başına yeri değildir. v1.1'in Set B'deki karelerinde (15 Aralık), çene
3B'de 1,6–1,8 mm öne alınınca +1,75 ± 0,65 mm okudu; burun ucu 1,5 mm öne alınınca −3,7 ± 0,4 mm okudu. Burun
bölümleriyle birlikte okunur. Çeneyi burundan ayırmak için çeneyi kullanmayan bir
hiza gerekir: PnP çene ucunu, kontur hizası çenenin önünü kullanıyor ve çenedeki değişimin ~%80'ini yutuyor.
Sn köşeli yüz dışbükeyliği de denendi: burundan bağımsız, ama Sn'nin derinliğine 1,6 kat bağlı; modelin Sn'si
fotoğraftakinden sığ olduğu için çeneyi ters yönde gösterdi.

Burun bölümleri (nose_regions): modelin ön yolunun fotoğraf silüetine işaretli uzaklığı (+ = model dışarıda: öne ya
da aşağı taşar), FLAME'in anatomik noktalarıyla bölünür:
- kök: glabella–nasion ortası → nasion–rhinion ortası
- sırt: → supratip
- uç: → kolumella noktası
- kolumella: → subnasale
Bu ölçü hizaya bağlıdır (likeness.profile_shape_errors: burunsuz ve çene altısız kontur): burnun yüzün geri
kalanına göre yerini de taşır. Gözle doğrulanmadı: v1.1'in burnunu basık ölçüyor (kök ve sırt dışarıda, uç ve
kolumella içeride), Eren kilde iyi buldu; beğenmediği kayıtlı modelin burnunu da v1.1'den iyi sayıyor (15 Aralık).

Sınırlar:
- Sakal ya da bıyık silüete girer.
- Fotoğraf maskesinin kenarı piksel düzeyinde kesin değildir (refine_silhouette).
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

SAMPLE_MM = 0.25  # ön yolun örnek aralığı
SMOOTH_MM = 0.4  # kontur pikselinin basamağını alan Gauss (σ)
PATH_MARGIN_MM = 8.0  # yol glabellanın üstüne ve çene ucunun altına bu kadar uzatılır
SPUR_WIDTH_MM = 3.0  # bundan ince çıkıntı silüetten kesilir (cut_spurs)
SPUR_MIN_MM = 8.0  # ... yol boyunca en az bu uzunluktaysa
REFINE_BAND_MM = 3.0  # fotoğraf maskesinin kenarında belirsiz şerit (refine_silhouette)
REFINE_ITERS = 5
REFINE_MARGIN_PX = 20
MIN_WINDOW = 3  # pencerede en az bu kadar örnek
CHIN_WINDOW_MM = 5.0  # çene penceresi çene ucunun bu kadar ötesine dek (yolun payından kısa)

# Çenenin pencereleri için model noktaları (likeness.profile_shape_priors), yol boyunca sırayla
CHIN_PRIORS = ("glabella", "nasion", "subnasale", "lower_lip", "chin")
# Burun bölümlerinin sınırları: FLAME'in anatomik noktaları (embedding.find_anatomical_flame_vertices), sırayla
NOSE_POINTS = ("glabella", "nasion", "rhinion", "supratip", "pronasale", "columella_point", "subnasale")
NOSE_REGIONS = ("root", "dorsum", "tip", "columella")


def front_path(
    mask: np.ndarray, face_right: bool, start: np.ndarray, end: np.ndarray, px_per_mm: float
) -> np.ndarray | None:
    """Silüetin start'tan (glabella) end'e (çene) ön yolu: (K, 2) (u, v) px; u yüz yönüne +, v aşağı +.

    start ve end görüntü pikselidir (x, y). Konturda onlara en yakın noktalar arasındaki kısa yol alınır: arka yol
    kafanın üstünden ve omuzlardan dolaşır. Yol iki uçta PATH_MARGIN_MM uzatılır, SAMPLE_MM aralıkla örneklenir.
    Kontur bulunamazsa None."""
    import cv2
    from scipy.ndimage import gaussian_filter1d

    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not found:
        return None
    contour = max(found, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    n = len(contour)
    i0 = int(np.argmin(np.linalg.norm(contour - np.asarray(start, np.float64), axis=1)))
    i1 = int(np.argmin(np.linalg.norm(contour - np.asarray(end, np.float64), axis=1)))
    forward = (i1 - i0) % n
    step = 1 if forward <= n - forward else -1
    length = min(forward, n - forward)
    margin = round(PATH_MARGIN_MM * px_per_mm)
    if length < 10 or length + 2 * margin >= n:
        return None
    pts = contour[(i0 + step * np.arange(-margin, length + margin + 1)) % n]
    pts = gaussian_filter1d(pts, SMOOTH_MM * px_per_mm, axis=0, mode="nearest")
    path = cut_spurs(
        _resample(pts, SAMPLE_MM * px_per_mm), SPUR_WIDTH_MM * px_per_mm, SPUR_MIN_MM / SAMPLE_MM
    )
    path = _resample(path, SAMPLE_MM * px_per_mm)
    if not face_right:
        path[:, 0] = -path[:, 0]
    return path


def _resample(pts: np.ndarray, step: float) -> np.ndarray:
    """Çoklu çizgiyi yay uzunluğunda step aralıkla yeniden örnekler."""
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    samples = np.linspace(0.0, arc[-1], max(int(arc[-1] / step) + 1, 2))
    return np.column_stack([np.interp(samples, arc, pts[:, 0]), np.interp(samples, arc, pts[:, 1])])


def cut_spurs(path: np.ndarray, width: float, min_samples: float) -> np.ndarray:
    """Yolun ince bir çıkıntıya girip geri döndüğü yerleri keser: yolda en az min_samples ötedeki bir noktaya
    width'ten yakın gelinen her yerde aradaki sapma atlanır (en uzak dönüşe kısa devre). Silüete karışan ince
    nesneler (kablo, kirpik, bölütleme sızıntısı) böyle gider. Yüzde böyle bir geri dönüş yoktur: burun sırtı ile
    kolumella, dudaklar ve çene birbirinden kalındır."""
    from scipy.spatial import cKDTree

    min_gap = max(int(min_samples), 2)
    tree = cKDTree(path)
    keep: list[int] = []
    i, last = 0, len(path) - 1
    while i <= last:
        keep.append(i)
        far = [j for j in tree.query_ball_point(path[i], width) if j - i >= min_gap]
        i = max(far) if far else i + 1
    return path[keep]


def refine_silhouette(
    rgb: np.ndarray, coarse: np.ndarray, px_per_mm: float, exclude: np.ndarray | None = None
) -> np.ndarray:
    """Fotoğrafın kişi maskesini görüntünün kendi kenarına oturtur (GrabCut, OpenCV).

    Bölütleme maskesi kaba bir ağdan büyütülür. Set B profillerinde kenarı görüntü kenarından ortalama 1–3 px
    dışarıda, yer yer ±9 px kayık (15 Aralık): subnasale köşesi yuvarlanır, aynı pozun üç karesinde silüet
    milimetrelerce oynar. Kaba maskenin kenarından REFINE_BAND_MM içerisi ve dışarısı belirsiz sayılır, ötesi kesin
    kişi ya da kesin arka plandır. GrabCut renk modelleri ve kenarlarla bu şeridi böler; maske şeritten öteye
    taşamaz. exclude (giysi) kesin arka plandır. Başın kutusunda çalışır (kare başına ~1 sn, 1600 px). Rastgele
    tohum sabittir: aynı girdi aynı maskeyi verir. Tutmazsa kaba maske döner (exclude çıkarılmış)."""
    import cv2

    mask = np.asarray(coarse, bool)
    drop = np.zeros_like(mask) if exclude is None else np.asarray(exclude, bool)
    mask = mask & ~drop
    if not mask.any():
        return mask
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, ys.min() - REFINE_MARGIN_PX), min(h, ys.max() + REFINE_MARGIN_PX + 1)
    x0, x1 = max(0, xs.min() - REFINE_MARGIN_PX), min(w, xs.max() + REFINE_MARGIN_PX + 1)
    crop = mask[y0:y1, x0:x1]
    band = max(2, round(REFINE_BAND_MM * px_per_mm))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    sure = cv2.erode(crop.astype(np.uint8), kernel) > 0
    maybe = cv2.dilate(crop.astype(np.uint8), kernel) > 0
    labels = np.full(crop.shape, cv2.GC_BGD, np.uint8)
    labels[maybe & ~crop] = cv2.GC_PR_BGD
    labels[crop & ~sure] = cv2.GC_PR_FGD
    labels[sure] = cv2.GC_FGD
    labels[drop[y0:y1, x0:x1]] = cv2.GC_BGD
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1], np.uint8), cv2.COLOR_RGB2BGR)
    try:
        cv2.setRNGSeed(0)  # GMM'lerin k-ortalamalar başlangıcı OpenCV'nin ortak üretecinden
        cv2.grabCut(
            bgr, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), REFINE_ITERS, cv2.GC_INIT_WITH_MASK
        )
    except cv2.error:
        return mask
    out = mask.copy()
    out[y0:y1, x0:x1] = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    return out & ~drop


def to_uv(xy: np.ndarray, face_right: bool) -> np.ndarray:
    """Görüntü pikseli ya da doğrultusu (x, y) → (u, v): u yüz yönüne +."""
    out = np.asarray(xy, np.float64).copy()
    if not face_right:
        out[..., 0] = -out[..., 0]
    return out


def edge_distance(mask: np.ndarray) -> np.ndarray:
    """Maskenin kenarına işaretli uzaklık (px; dışarıda +). Kontur noktaları kenar piksellerinin merkezidir, yani
    gerçek kenarın yarım piksel içi: alan, kenarları çakışan iki silüette bir silüetin konturunu öbürünün alanında
    0 okutacak biçimde yarım piksel kaydırılır (kenar pikseli 0, bir dışı +1, bir içi −1)."""
    import cv2

    m = np.asarray(mask, np.uint8)
    inside = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform(1 - m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.where(m > 0, 1.0 - inside, outside).astype(np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _outward(direction: np.ndarray) -> np.ndarray:
    """Yol yönündeki bir doğrultuya dik, yüzün dışına bakan birim vektör. Yol alından çeneye iner ve yüz hep −u
    yanında kalır: doğrultu 90° döndürülür."""
    d = _unit(np.asarray(direction, np.float64))
    return np.array([d[1], -d[0]])


def chin_angle(
    path: np.ndarray, priors: dict[str, np.ndarray], ahead: np.ndarray
) -> tuple[float, float] | None:
    """(∠N'–Prn–Pg' derece, |Prn–Pg'| px). priors: CHIN_PRIORS adları → (u, v) px, modelin noktalarının izdüşümü;
    ahead: kameranın ön yönü (u, v), birim. Pencereler kurulamazsa ya da çene tepe yapmıyorsa None."""
    near = {name: int(np.argmin(np.linalg.norm(path - priors[name], axis=1))) for name in CHIN_PRIORS}
    if any(near[a] >= near[b] for a, b in pairwise(CHIN_PRIORS)):
        return None
    prn = near["nasion"] + int(np.argmax(path[near["nasion"] : near["subnasale"] + 1] @ ahead))
    glabella = near["glabella"]
    start = near["lower_lip"]
    end = min(near["chin"] + round(CHIN_WINDOW_MM / SAMPLE_MM), len(path) - 1)
    if prn - glabella - 1 < MIN_WINDOW or start <= prn or end - start + 1 < MIN_WINDOW:
        return None
    normal = _outward(path[prn] - path[glabella])
    nasion = glabella + 1 + int(np.argmin((path[glabella + 1 : prn] - path[glabella]) @ normal))
    rays = path[start : end + 1] - path[prn]
    cos = rays @ _unit(path[nasion] - path[prn]) / np.maximum(np.linalg.norm(rays, axis=1), 1e-9)
    # B': açının en küçük olduğu yer (alt dudak bu pencereye girmez); Pg' ondan sonra en büyük
    sulcus = int(np.argmax(cos[: near["chin"] - start + 1]))
    pogonion = sulcus + int(np.argmin(cos[sulcus:]))
    if pogonion in (sulcus, len(cos) - 1):
        return None
    angle = float(np.degrees(np.arccos(np.clip(cos[pogonion], -1.0, 1.0))))
    return angle, float(np.linalg.norm(rays[pogonion]))


def nose_regions(
    path: np.ndarray,
    points: dict[str, np.ndarray],
    distance: np.ndarray,
    face_right: bool,
    px_per_mm: float,
) -> dict[str, float]:
    """Modelin ön yolunun fotoğraf silüetine işaretli uzaklığı (mm, + = model dışarıda), burun bölümlerinde
    (NOSE_REGIONS) ortalama. points: NOSE_POINTS adları → (u, v) px; distance: fotoğraf maskesinin edge_distance'ı.
    Noktalar yolda sırasız düşerse boş."""
    from scipy.ndimage import map_coordinates

    idx = [int(np.argmin(np.linalg.norm(path - points[name], axis=1))) for name in NOSE_POINTS]
    if any(a >= b for a, b in pairwise(idx)):
        return {}
    glabella, nasion, rhinion, supratip, _, columella, subnasale = idx
    bounds = {
        "root": ((glabella + nasion) // 2, (nasion + rhinion) // 2),
        "dorsum": ((nasion + rhinion) // 2, supratip),
        "tip": (supratip, columella),
        "columella": (columella, subnasale),
    }
    x = path[:, 0] if face_right else -path[:, 0]
    d = map_coordinates(distance, [path[:, 1], x], order=1, mode="nearest") / px_per_mm
    return {name: float(d[lo : hi + 1].mean()) for name, (lo, hi) in bounds.items()}


def shape_errors(
    photo_mask: np.ndarray,
    model_mask: np.ndarray,
    face_right: bool,
    priors_px: dict[str, np.ndarray],
    nose_px: dict[str, np.ndarray],
    ahead: np.ndarray,
    px_per_mm: float,
) -> dict[str, float]:
    """±90° profil biçimi (model − foto). priors_px (CHIN_PRIORS) ve nose_px (NOSE_POINTS): adlar → görüntü pikseli
    (x, y), modelin noktalarının bu kameradaki izdüşümü; ahead: kameranın ön yönü, görüntüde (x, y). Bulunamayan ölçü
    sonuçta yoktur."""
    if (
        px_per_mm <= 0
        or any(n not in priors_px for n in CHIN_PRIORS)
        or any(n not in nose_px for n in NOSE_POINTS)
    ):
        return {}
    start, end = priors_px["glabella"], priors_px["chin"]
    model_path = front_path(model_mask, face_right, start, end, px_per_mm)
    photo_path = front_path(photo_mask, face_right, start, end, px_per_mm)
    if model_path is None or photo_path is None:
        return {}
    out: dict[str, float] = {}
    priors = {name: to_uv(priors_px[name], face_right) for name in CHIN_PRIORS}
    forward = _unit(to_uv(ahead, face_right))
    chin_model, chin_photo = chin_angle(model_path, priors, forward), chin_angle(photo_path, priors, forward)
    if chin_model is not None and chin_photo is not None:
        diff = chin_model[0] - chin_photo[0]
        out["profile_chin_angle_signed_deg"] = diff
        out["profile_chin_signed_mm"] = math.radians(diff) * chin_photo[1] / px_per_mm
    points = {name: to_uv(nose_px[name], face_right) for name in NOSE_POINTS}
    regions = nose_regions(model_path, points, edge_distance(photo_mask), face_right, px_per_mm)
    out.update({f"profile_nose_{name}_signed_mm": value for name, value in regions.items()})
    return out
