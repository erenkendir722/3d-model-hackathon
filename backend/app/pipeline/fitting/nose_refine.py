"""Kişiye özgü burun ince ayarı: yoğun burun noktaları + ±90° profil silüeti + önden kanat genişliği.

Sahip: Ayhan.
PLAN.md §3 şartnamesi:
- Değişkenler: yalnız burun bölgesinde vertex ofsetleri δ (2 halka yumuşak sönüm, dışarıda 0).
- Düzenlileştirme: diferansiyel Laplace pürüzsüzlüğü + büyüklük sınırı (≤12 mm).
- Profil silüeti: kişi segmentasyonundan alından çeneye ön kontur çıkarılır; profil kamerası önce
  burun dışı alın/çene hattıyla 2D öteleme/ölçek ile hizalanır; nasion-subnasale arasındaki gerçek
  burun eğrisi ile mesh'in izdüşen sırt/uç hattı eşleştirilir.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.config import get_settings
from app.pipeline import landmarks
from app.pipeline.fitting.losses import (
    build_mesh_laplacian_indices,
    differential_laplacian_loss,
)
from app.pipeline.fitting.multiview_fit import FITTING_DEVICE, FitResult
from app.pipeline.flame.embedding import (
    NOSE_MP_SET,
    build_nose_regions_proposal,
    compute_mirror_map,
    find_anatomical_flame_vertices,
    is_oblique_observation,
    load_mp_flame_embedding,
)
from app.pipeline.io import LoadedImage
from app.pipeline.segmentation import Masks, segment

log = logging.getLogger(__name__)

MAX_OFFSET_M = 0.015  # en fazla ±15 mm elastik ince ayar (belirgin kemer ve uç çıkıklığı için)
SILHOUETTE_BAND_MM = 1.5  # silüet eşleştirmesinde satır bandı: her bantta yalnız en öndeki nokta
# Emniyet: ince ayar sonrası pronasale-subnasale-labrale superius açısı bu aralık dışındaysa sonuç atılır
NASOLABIAL_RANGE_DEG = (75.0, 155.0)
# YOLO-pose profil kamerasının silüet hizası, YOLO noktalarının izdüşüm hatasını bundan fazla büyütürse atılır
# (px; en az, ya da önceki hatanın %25'i). kisi1'de hiza tuttu ama hata 11,7 -> 49 px oldu, NL 165° ile red geldi.
YOLO_ALIGN_MAX_WORSENING_PX = 3.0
# Üst dudak (filtrum → labrale superius) subnasale'nin yer değiştirmesini izler. Dudakta gözlem yok; zarf dışında
# kalınca subnasale 2-3 mm öne gelirken ls yerinde duruyor, aradaki basamak nazolabial açıyı 8-22° açıyordu.
# Ağırlık ls'nin UPPER_LIP_FADE_M altında (stomion) ve yanlarda ağız köşesine varmadan 0'a söner.
UPPER_LIP_FADE_M = 0.003
UPPER_LIP_HALF_WIDTH_M = (0.010, 0.020)  # |x| bu aralıkta 1 → 0
UPPER_LIP_FOLLOW = 6e-3  # izleme terimi ağırlığı, mm² başına
# Çapraz (45°) MP görünümlerinde yan kanat/delik noktaları (79/309, 49/279, 129/358) kanat oluğunu +2,5 mm öne çekip
# burun çıkıntısını 3,4 mm bastırıyordu; kanat genişliği önden alınır, çaprazda yalnız orta hat sırt/uç/kolumella kullanılır.
OBLIQUE_MIDLINE_ONLY = True
PROF_WEIGHT = 4.2
PROF_INFRA_FRAC = 0.35  # 90° silüet alt sınırını pronasale'den columella_point'e doğru uzatma oranı
_NOSE_MIDLINE_MP = {9, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327}
# Ters üçgen onarımı: profil silüeti yalnız dar orta hat zincirini (|x| ≤ 4,5 mm) öne çekince yanlar geride kalıp
# üçgenler katlanıyordu (14 kişide 5 foto 519, 3 foto 144 ters üçgen; tarayıcı ters yüzü çizmez → burunda delik).
# İnce ayardan sonra ters üçgen çevresinde yer değiştirme komşu ortalamasına yumuşatılır: ters üçgen 0/0, 5 foto
# kendi profiline kontur 2,51 -> 2,29 mm, silüet kemeri fotoğrafla r +0,08 -> +0,49; 3 foto kont/sıra değişmedi.
# Optimizasyona normal menteşe cezası eklemek Adam ile salındı (kont 3,74 -> 4,86), elendi.
UNFOLD_MAX_ITER = 60


@dataclass
class NoseRefineResult:
    """Burun ince ayarı çıktısı ve profil kontur hatası (mm)."""

    vertices: np.ndarray  # (5023, 3) float32, metre
    cameras: list[dict[str, Any]]  # fotoğraf alanlarının kameraları (profil kamerası silüetle hizalanmış olabilir)
    contour_error_before_mm: float | None = None
    contour_error_after_mm: float | None = None
    all_cameras: dict[str, dict[str, Any]] = field(default_factory=dict)  # video_<i> dahil; doku bunu kullanır
    accepted: bool = True  # False: ince ayar emniyet denetiminden geçemedi, oturtma vertex'leri döndü
    # FitResult.estimated_views: kamerası varsayım olan görünümler (silüete hizalansa da doku için güvenilmez)
    estimated_views: list[str] = field(default_factory=list)
    # Silüeti hedef olarak kullanılan ±90° profiller. Yüklenip burada olmayan profil hizalanamadı ya da
    # silüeti çıkmadı: orkestratör PROFILE_MISALIGNED uyarısı verir.
    profiles_used: list[str] = field(default_factory=list)


def _nasolabial_deg(vertices: np.ndarray, lms_idx: dict[str, int]) -> float:
    """Orta hat profil düzleminde (y, z) pronasale-subnasale-labrale superius açısı, derece."""
    prn, sub, ls = (vertices[lms_idx[k], 1:].astype(np.float64) for k in ("pronasale", "subnasale", "labrale_superius"))
    a, b = prn - sub, ls - sub
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _px_per_mm(cam_dict: dict[str, Any], z: np.ndarray) -> float:
    return float(cam_dict["K"][0][0]) / max(float(np.median(z)), 1e-6) / 1000.0


def _outermost_pairs(
    px: np.ndarray,
    is_right: bool,
    contour_x: dict[int, float],
    band_px: float,
    y_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Her yatay bantta silüeti oluşturan (en öndeki) mesh noktası ve o satırdaki fotoğraf silüeti x'i.

    Profilde bir satırın silüetini yalnız en öndeki nokta oluşturur. Gerideki noktalar (kolumella altı,
    burun deliği tabanı) da silüete çekilirse burun ile üst dudak arasındaki çukur dolar ve gaga oluşur.
    """
    sign = 1.0 if is_right else -1.0
    bands = np.floor(px[:, 1] / max(band_px, 1.0)).astype(np.int64)
    best: dict[int, int] = {}
    for i, b in enumerate(bands.tolist()):
        j = best.get(b)
        if j is None or sign * px[i, 0] > sign * px[j, 0]:
            best[b] = i
    idx: list[int] = []
    tgt: list[float] = []
    for i in best.values():
        if y_range is not None and not (y_range[0] <= px[i, 1] <= y_range[1]):
            continue
        yi = round(float(px[i, 1]))
        if yi in contour_x:
            idx.append(i)
            tgt.append(contour_x[yi])
    return np.asarray(idx, dtype=np.int64), np.asarray(tgt, dtype=np.float64)


def _silhouette_landmark_rows(
    contour_x: dict[int, float], is_right: bool, y_tip_pred: float, nose_len_px: float
) -> dict[str, tuple[float, float]] | None:
    """Profil silüetinden glabella, nasion, pronasale, subnasale ve labrale superius (x, y) noktalarını bulur.

    Arama mesh'in tahmini burun ucu satırı çevresinde yapılır; dikey hizasızlık ±%80 burun boyuna kadar tolere edilir.
    """
    length = max(nose_len_px, 10.0)
    y_lo, y_hi = int(y_tip_pred - 2.4 * length), int(y_tip_pred + 1.6 * length)
    ys = np.arange(y_lo, y_hi + 1)
    xs = np.array([contour_x.get(int(y), np.nan) for y in ys], dtype=np.float64)
    ok = ~np.isnan(xs)
    if ok.mean() < 0.7:
        return None
    xs = np.interp(ys, ys[ok], xs[ok])
    sign = 1.0 if is_right else -1.0
    k = max(3, int(0.06 * length) * 2 + 1)
    fwd = np.convolve(np.pad(sign * xs, k // 2, mode="edge"), np.ones(k) / k, mode="valid")

    def arg(lo: float, hi: float, fn: Any) -> int | None:
        a, b = max(0, int(lo)), min(len(fwd), int(hi))
        return a + int(fn(fwd[a:b])) if b - a >= 3 else None

    off = y_lo  # dizi indeksi + off = piksel satırı
    i_tip = arg(y_tip_pred - 0.8 * length - off, y_tip_pred + 0.8 * length - off, np.argmax)
    if i_tip is None:
        return None
    i_nas = arg(i_tip - 1.5 * length, i_tip - 0.4 * length, np.argmin)
    i_sub = arg(i_tip + 0.05 * length, i_tip + 0.6 * length, np.argmin)
    if i_nas is None or i_sub is None:
        return None
    i_gl = arg(i_nas - 0.6 * length, i_nas - 0.1 * length, np.argmax)
    i_ls = arg(i_sub + 0.05 * length, i_sub + 0.6 * length, np.argmax)
    if i_gl is None or i_ls is None or not (i_gl < i_nas < i_tip < i_sub < i_ls):
        return None
    return {
        name: (float(xs[i]), float(ys[i]))
        for name, i in (
            ("glabella", i_gl),
            ("nasion", i_nas),
            ("pronasale", i_tip),
            ("subnasale", i_sub),
            ("labrale_superius", i_ls),
        )
    }


def _align_profile_camera_similarity(
    vertices: np.ndarray,
    lms_idx: dict[str, int],
    cam_dict: dict[str, Any],
    contour_x: dict[int, float],
    is_right: bool,
) -> dict[str, Any] | None:
    """MediaPipe'ın yüz bulamadığı profilde kamerayı silüete 2D benzerlikle (ölçek + yatay + dikey) hizalar.

    Hizalama burun DIŞI noktalarla yapılır (glabella, nasion, labrale superius): burun ucu ve subnasale
    ince ayarın kendisinin bulacağı şeydir, onlara hizalamak burun farkını ölçeğe gömerdi.
    Görüntü düzleminde u' = s·u + t, K matrisine yazılır: K' = [[s·fx, 0, s·cx+tx], [0, s·fy, s·cy+ty], [0, 0, 1]].
    """
    names = ("glabella", "nasion", "pronasale", "labrale_superius")
    px, _ = _project_np(vertices[[lms_idx[n] for n in names]], cam_dict)
    pred = dict(zip(names, px, strict=True))
    nose_len_px = float(np.linalg.norm(pred["pronasale"] - pred["nasion"]))
    sil = _silhouette_landmark_rows(contour_x, is_right, float(pred["pronasale"][1]), nose_len_px)
    if sil is None:
        return None
    anchors = ("glabella", "nasion", "labrale_superius")
    p = np.stack([pred[n] for n in anchors])
    q = np.array([sil[n] for n in anchors], dtype=np.float64)
    pc, qc = p.mean(axis=0), q.mean(axis=0)
    denom = float(((p - pc) ** 2).sum())
    if denom < 1e-6:
        return None
    s = float(np.clip(((p - pc) * (q - qc)).sum() / denom, 0.85, 1.18))
    t = qc - s * pc
    resid = float(np.sqrt((((s * p + t) - q) ** 2).sum(axis=1).mean()))
    if resid > 0.15 * nose_len_px * s:
        log.warning("profil silüet hizası tutarsız (artık %.1f px)", resid)
        return None
    k_old = np.asarray(cam_dict["K"], dtype=np.float64)
    k_new = [
        [s * k_old[0, 0], 0.0, s * k_old[0, 2] + t[0]],
        [0.0, s * k_old[1, 1], s * k_old[1, 2] + t[1]],
        [0.0, 0.0, 1.0],
    ]
    return {**cam_dict, "K": k_new}


def _build_two_ring_nose_envelope(faces: np.ndarray, n_verts: int, core_ids: list[int]) -> np.ndarray:
    """Çekirdek burun bölgesinde 1.0, 1. halkada 0.55, 2. halkada 0.22, dışarıda 0.0 olan yumuşak zarf."""
    adj: list[set[int]] = [set() for _ in range(n_verts)]
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        adj[ia].update((ib, ic))
        adj[ib].update((ia, ic))
        adj[ic].update((ia, ib))

    core_set = set(core_ids)
    ring1: set[int] = set()
    for vi in core_set:
        ring1.update(adj[vi] - core_set)
    ring2: set[int] = set()
    for vi in ring1:
        ring2.update(adj[vi] - core_set - ring1)

    env = np.zeros(n_verts, dtype=np.float32)
    for vi in core_set:
        env[vi] = 1.0
    for vi in ring1:
        env[vi] = 0.55
    for vi in ring2:
        env[vi] = 0.22
    return env


def _upper_lip_weights(v: np.ndarray, lms_idx: dict[str, int]) -> np.ndarray:
    """Üst dudak ön yüzü için 0-1 ağırlık: subnasale altından ls'ye 1, ls altında stomiona doğru ve yanlarda
    ağız köşesine doğru doğrusal sönüm. `v` kanonik çerçevede (şablon ya da oturtma)."""
    sub, ls = v[lms_idx["subnasale"]], v[lms_idx["labrale_superius"]]
    y, ax = v[:, 1], np.abs(v[:, 0])
    vert = np.clip((y - (ls[1] - UPPER_LIP_FADE_M)) / UPPER_LIP_FADE_M, 0.0, 1.0)
    x0, x1 = UPPER_LIP_HALF_WIDTH_M
    lat = np.clip((x1 - ax) / (x1 - x0), 0.0, 1.0)
    # Yalnız ön yüz: ağız içi ve yanak arkası dışarıda kalır
    region = (y <= sub[1]) & (v[:, 2] >= ls[2] - 0.010)
    return np.where(region, vert * lat, 0.0).astype(np.float32)


def _extract_profile_front_contour(person_mask: np.ndarray, is_right_profile: bool) -> dict[int, float]:
    """Kişi maskesinden her görüntü satırı (y) için yüzün ön profil x koordinatını çıkarır."""
    import cv2

    # Küçük gürültü adacıklarını temizle, en büyük bağlı bileşeni al
    m_u8 = person_mask.astype(np.uint8) * 255
    num_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(m_u8)
    if num_lbl > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m_u8 = ((lbl == largest).astype(np.uint8)) * 255
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contour_x: dict[int, float] = {}
    h = m_u8.shape[0]
    for y in range(h):
        xs = np.flatnonzero(m_u8[y] > 0)
        if len(xs) >= 8:
            # right90: burun görüntüde sağa (+X) bakar -> en sağ kenar; left90: sola (-X) bakar -> en sol kenar
            contour_x[y] = float(xs[-1] if is_right_profile else xs[0])
    return contour_x


def _obs_reproj_median_px(
    pts: np.ndarray, mp_indices: np.ndarray, ob: landmarks.FaceObservation, cam_dict: dict[str, Any]
) -> float:
    """Gözlemin geçerli noktaları ile gömülü noktaların izdüşümü arasındaki medyan uzaklık, px."""
    tgt = ob.landmarks_px[mp_indices].astype(np.float64)
    ok = np.isfinite(tgt).all(axis=1)
    if ob.valid is not None:
        ok &= ob.valid[mp_indices]
    if not ok.any():
        return float("inf")
    uv, _ = _project_np(pts[ok], cam_dict)
    return float(np.median(np.linalg.norm(uv - tgt[ok], axis=1)))


def _project_np(pts: np.ndarray, cam_dict: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    k_mat = np.asarray(cam_dict["K"], dtype=np.float64)
    r_mat = np.asarray(cam_dict["R"], dtype=np.float64)
    t_vec = np.asarray(cam_dict["t"], dtype=np.float64).reshape(3)
    cam_pts = pts.astype(np.float64) @ r_mat.T + t_vec
    z = np.maximum(cam_pts[:, 2], 1e-6)
    uvw = cam_pts @ k_mat.T
    return (uvw[:, :2] / z[:, None]).astype(np.float64), z


def _unfold_flipped(
    v_base: np.ndarray,
    v_ref: np.ndarray,
    faces: np.ndarray,
    envelope: np.ndarray,
    max_iter: int = UNFOLD_MAX_ITER,
) -> tuple[np.ndarray, int, int]:
    """Ters dönen üçgenlerin vertex'lerinde (ve 1 halkasında) yer değiştirmeyi komşu ortalamasına yumuşatır.

    Yalnız zarf içi (envelope > 0) vertex'ler değişir; ters üçgen kalmayınca durur. (vertex'ler, kalan ters üçgen,
    yineleme) döner. Yer değiştirme alanı yerelde düzleşince üçgen yönü oturtmanınkine döner.
    """
    delta = (v_ref - v_base).astype(np.float64)
    n_v = len(v_base)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    from scipy.sparse import coo_matrix

    adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_v, n_v)).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    movable = envelope > 0
    f_env = faces[movable[faces].any(axis=1)]
    vb = v_base.astype(np.float64)
    n0 = np.cross(vb[f_env[:, 1]] - vb[f_env[:, 0]], vb[f_env[:, 2]] - vb[f_env[:, 0]])

    def flipped() -> np.ndarray:
        v = vb + delta
        n1 = np.cross(v[f_env[:, 1]] - v[f_env[:, 0]], v[f_env[:, 2]] - v[f_env[:, 0]])
        return f_env[(n0 * n1).sum(axis=1) < 0]

    bad = flipped()
    it, rings, prev = 0, 1, len(bad)
    while len(bad) and it < max_iter:
        sel = np.zeros(n_v, bool)
        sel[bad.ravel()] = True
        for _ in range(rings):  # takılırsa komşuluk genişler
            sel |= np.asarray(adj[sel].sum(axis=0)).ravel() > 0
        sel &= movable
        avg = (adj @ delta) / np.maximum(deg, 1.0)[:, None]
        delta[sel] = avg[sel]
        bad = flipped()
        it += 1
        if len(bad) >= prev:
            rings = min(rings + 1, 6)
        prev = len(bad)
    return (vb + delta).astype(np.float32), len(bad), it


def flipped_face_count(v_before: np.ndarray, v_after: np.ndarray, faces: np.ndarray) -> int:
    """Normali ters dönen (n_önce · n_sonra < 0) üçgen sayısı; yalnız yeri değişen üçgenler sayılır."""
    moved = (np.abs(v_after - v_before) > 1e-7).any(axis=1)[faces].any(axis=1)
    if not moved.any():
        return 0
    f = faces[moved]

    def nrm(v: np.ndarray) -> np.ndarray:
        v = v.astype(np.float64)
        return np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])

    return int(((nrm(v_before) * nrm(v_after)).sum(axis=1) < 0).sum())


def _dorsum_profile_chain_indices(vertices: np.ndarray, nose_ids: list[int], lms_idx: dict[str, int]) -> np.ndarray:
    """Nasion ile Subnasale arasında orta hat burun sırtı/ucu/kolumella omurga vertex'lerini sıralı döndürür."""
    nas_y = float(vertices[lms_idx["nasion"], 1])
    sub_y = float(vertices[lms_idx["subnasale"], 1])
    cand = [
        vi
        for vi in nose_ids
        if abs(float(vertices[vi, 0])) <= 0.0045 and (sub_y - 0.002) <= float(vertices[vi, 1]) <= (nas_y + 0.003)
    ]
    if len(cand) < 5:
        cand = [
            lms_idx["nasion"],
            lms_idx["rhinion"],
            lms_idx["supratip"],
            lms_idx["pronasale"],
            lms_idx["columella_point"],
            lms_idx["subnasale"],
        ]
    cand_sorted = sorted(set(cand), key=lambda idx: -float(vertices[idx, 1]))
    return np.array(cand_sorted, dtype=np.int64)


def _measure_profile_contour_error_mm(
    vertices: np.ndarray,
    chain_idx: np.ndarray,
    cam_dict: dict[str, Any],
    contour_x: dict[int, float],
    is_right: bool,
) -> float | None:
    """Mesh'in izdüşen burun profili (her bantta en öndeki nokta) ile fotoğraf silüeti arasındaki ortalama fark, mm."""
    px, z = _project_np(vertices[chain_idx], cam_dict)
    ppm = _px_per_mm(cam_dict, z)
    idx, tgt = _outermost_pairs(px, is_right, contour_x, SILHOUETTE_BAND_MM * ppm)
    if len(idx) < 5:
        return None
    return float(np.mean(np.abs(px[idx, 0] - tgt))) / ppm


def refine_nose(
    fit: FitResult,
    images: dict[str, LoadedImage],
    observations: dict[str, landmarks.FaceObservation | None] | None = None,
    masks_by_slot: dict[str, Masks] | None = None,
    iters: int = 115,
) -> NoseRefineResult:
    """Oturtulmuş FLAME kafasının burun bölgesini çok açılı yoğun noktalar ve profil silüetiyle inceltir."""
    import torch
    import torch.nn.functional as f_nn

    device_str = FITTING_DEVICE
    device = torch.device(device_str)

    v_base_np = fit.vertices.astype(np.float32).copy()
    faces = fit.faces
    n_verts = len(v_base_np)

    regions = build_nose_regions_proposal()["regions"]
    lms_idx = find_anatomical_flame_vertices()
    lip_w_np = _upper_lip_weights(v_base_np, lms_idx)
    lip_w_np[regions["nose_all"]] = 0.0  # burun çekirdeği kendi gözlemleriyle oturur, dudağı izlemez
    envelope_np = np.maximum(_build_two_ring_nose_envelope(faces, n_verts, regions["nose_all"]), lip_w_np)
    chain_idx_np = _dorsum_profile_chain_indices(v_base_np, regions["nose_all"], lms_idx)

    emb = load_mp_flame_embedding()
    nose_emb_mask = np.array([int(m) in NOSE_MP_SET for m in emb.mp_indices], dtype=bool)

    obs_map: dict[str, landmarks.FaceObservation] = {}
    if observations:
        for k, ob in observations.items():
            if ob is not None:
                obs_map[k] = ob

    cam_by_view: dict[str, dict[str, Any]] = {
        c["view"]: dict(c) for c in fit.cameras
    }
    for k, c in fit.all_cameras.items():
        cam_by_view.setdefault(k, dict(c))

    # 1. ±90° profil silüeti hedeflerini hazırla
    profile_targets: list[tuple[str, bool, dict[str, Any], dict[int, float]]] = []
    for p_slot, is_right in (("right90", True), ("left90", False)):
        if p_slot not in images or p_slot not in cam_by_view:
            continue
        try:
            m_prof = (
                masks_by_slot[p_slot]
                if (masks_by_slot and p_slot in masks_by_slot)
                else segment(images[p_slot].rgb, use_yolo=False)
            )
            contour_x = _extract_profile_front_contour(m_prof.person, is_right_profile=is_right)
            if len(contour_x) < 40:
                continue
            # Kamera MediaPipe yüz noktasıyla kurulmadıysa (varsayılan ±90° ya da kaba 3-nokta YOLO-pose)
            # silüetin burun dışı alın/çene hattına ölçek + yatay + dikey hizala.
            cam_aligned = cam_by_view[p_slot]
            needs_sil_align = (
                p_slot in fit.estimated_views
                or p_slot not in obs_map
                or obs_map[p_slot].source == "yolo_pose"
            )
            if needs_sil_align:
                cam_sim = _align_profile_camera_similarity(v_base_np, lms_idx, cam_aligned, contour_x, is_right)
                if cam_sim is not None and p_slot in obs_map:
                    # YOLO noktalarıyla kurulmuş kamera: hiza o noktalardan uzaklaştırıyorsa silüet yanıltıyordur
                    # (sakal, bıyık, saç). Hizasız kamera kalır; YOLO kameraları zaten 3-14 px oturuyor.
                    pts_prof = emb.evaluate_numpy(v_base_np, faces, oblique=True)
                    e0 = _obs_reproj_median_px(pts_prof, emb.mp_indices, obs_map[p_slot], cam_aligned)
                    e1 = _obs_reproj_median_px(pts_prof, emb.mp_indices, obs_map[p_slot], cam_sim)
                    if e1 > e0 + max(YOLO_ALIGN_MAX_WORSENING_PX, 0.25 * e0):
                        log.warning(
                            "%s silüet hizası YOLO noktalarından uzaklaştırıyor (%.1f -> %.1f px), kullanılmıyor",
                            p_slot,
                            e0,
                            e1,
                        )
                        cam_sim = None
                if cam_sim is None:
                    if p_slot in fit.estimated_views or p_slot not in obs_map:
                        log.warning("profil kamerası silüete hizalanamadı, %s silüeti kullanılmıyor", p_slot)
                        continue
                else:
                    cam_aligned = cam_sim
                    cam_by_view[p_slot] = cam_aligned
            profile_targets.append((p_slot, is_right, cam_aligned, contour_x))
        except Exception:
            log.exception("profil silüeti çıkarılamadı: %s", p_slot)

    profiles_used = [slot for slot, *_ in profile_targets]

    # 2. Ön görünüm YOLO-seg burun kanadı genişliği hedefi (varsa)
    front_alar_span_px: tuple[float, float] | None = None
    if "front" in images and "front" in cam_by_view:
        try:
            m_front = (
                masks_by_slot["front"]
                if (masks_by_slot and "front" in masks_by_slot)
                else (segment(images["front"].rgb, use_yolo=True) if get_settings().enable_classifiers else None)
            )
            if m_front is not None and m_front.has_yolo and m_front.nose is not None and m_front.nose.sum() > 100:
                xs_n = np.where(m_front.nose)[1]
                # Sol (%2) ve sağ (%98) kanat dış piksel sınırları (görüntüde sol=alare_right, sağ=alare_left)
                front_alar_span_px = (float(np.percentile(xs_n, 2)), float(np.percentile(xs_n, 98)))
        except Exception:
            log.exception("ön burun maskesi kanat ölçümü atlandı")

    # Başlangıç profil kontur hatasını ölç
    err_before_list = [
        e
        for (_, is_r, c_al, cx_map) in profile_targets
        if (e := _measure_profile_contour_error_mm(v_base_np, chain_idx_np, c_al, cx_map, is_r)) is not None
    ]
    err_before = float(np.mean(err_before_list)) if err_before_list else None

    # Gözlem veya silüet yoksa dokunmadan dön
    has_obs = any(s in cam_by_view for s in obs_map)
    if not has_obs and not profile_targets and front_alar_span_px is None:
        updated_photo_cams = [cam_by_view[c["view"]] for c in fit.cameras]
        return NoseRefineResult(
            vertices=v_base_np,
            cameras=updated_photo_cams,
            all_cameras={k: cam_by_view.get(k, c) for k, c in fit.all_cameras.items()},
            estimated_views=list(fit.estimated_views),
            profiles_used=profiles_used,
        )

    v_base_t = torch.tensor(v_base_np, dtype=torch.float32, device=device)
    faces_t = torch.tensor(faces, dtype=torch.long, device=device)
    env_t = torch.tensor(envelope_np, dtype=torch.float32, device=device).unsqueeze(1)  # (5023, 1)

    src_i, dst_i, deg_inv = build_mesh_laplacian_indices(faces, n_verts)
    src_t = torch.tensor(src_i, dtype=torch.long, device=device)
    dst_t = torch.tensor(dst_i, dtype=torch.long, device=device)
    deg_t = torch.tensor(deg_inv, dtype=torch.float32, device=device)
    lap_w_t = torch.tensor((envelope_np > 0).astype(np.float32), device=device)

    lip_ids_np = np.flatnonzero(lip_w_np > 0)
    lip_ids_t = torch.as_tensor(lip_ids_np, dtype=torch.long, device=device)
    lip_f_t = torch.as_tensor(lip_w_np[lip_ids_np], dtype=torch.float32, device=device).view(-1, 1)
    raw_delta = torch.zeros((n_verts, 3), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([raw_delta], lr=0.0015)
    # Sol-sağ simetrik ofset: profil silüeti yanal (X) bilgi taşımaz; serbest ofset burun sırtını yana eğiyordu
    # (ölçüm: rhinion 4 mm, nasion 11 mm). Ofset her adımda aynalanır: optimizasyon simetrik çözümü arar.
    mirror_t = torch.as_tensor(compute_mirror_map(), dtype=torch.long, device=device)
    flip_x = torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float32, device=device)

    def offset(raw: Any) -> Any:
        d = MAX_OFFSET_M * torch.tanh(raw / MAX_OFFSET_M) * env_t
        return 0.5 * (d + d[mirror_t] * flip_x)

    emb_obl = emb.for_view(oblique=True)
    nose_mp_idx = emb.mp_indices[nose_emb_mask]
    nose_f_idx = torch.tensor(emb.face_indices[nose_emb_mask], dtype=torch.long, device=device)
    nose_bary = torch.tensor(emb.bary_coords[nose_emb_mask], dtype=torch.float32, device=device)
    nose_f_idx_obl = torch.tensor(emb_obl.face_indices[nose_emb_mask], dtype=torch.long, device=device)
    nose_bary_obl = torch.tensor(emb_obl.bary_coords[nose_emb_mask], dtype=torch.float32, device=device)
    chain_t = torch.tensor(chain_idx_np, dtype=torch.long, device=device)

    def cam_tensors(cdict: dict[str, Any]) -> tuple[Any, Any, Any, float]:
        kt = torch.tensor(cdict["K"], dtype=torch.float32, device=device)
        rt = torch.tensor(cdict["R"], dtype=torch.float32, device=device)
        tt = torch.tensor(cdict["t"], dtype=torch.float32, device=device).view(1, 3)
        diag = float(max(cdict["width"], cdict["height"]) * 0.35)
        return kt, rt, tt, diag

    obs_cam_cache = []
    for vname, ob in obs_map.items():
        if vname not in cam_by_view:
            continue
        kt, rt, tt, diag = cam_tensors(cam_by_view[vname])
        # YOLO-pose gözleminde yalnız ölçülen noktalar (valid) hedeftir; çapraz MP'de yalnız orta hat kullanılır
        ok = ob.valid[nose_mp_idx].copy() if ob.valid is not None else np.ones(len(nose_mp_idx), dtype=bool)
        if OBLIQUE_MIDLINE_ONLY and is_oblique_observation(ob):
            ok &= np.array([int(m) in _NOSE_MIDLINE_MP for m in nose_mp_idx], dtype=bool)
        if not ok.any():
            continue
        sel_t = torch.as_tensor(np.flatnonzero(ok), dtype=torch.long, device=device)
        tgt = torch.tensor(ob.landmarks_px[nose_mp_idx][ok], dtype=torch.float32, device=device)
        obs_w = 0.25 if ob.source == "yolo_pose" else 1.0
        obs_cam_cache.append((kt, rt, tt, diag, tgt, sel_t, is_oblique_observation(ob), obs_w))
    has_obl_obs = any(item[6] for item in obs_cam_cache)

    prof_cache = []
    for _, is_right, cdict, cx_map in profile_targets:
        kt, rt, tt, diag = cam_tensors(cdict)
        _, z_chain = _project_np(v_base_np[chain_idx_np], cdict)
        band_px = SILHOUETTE_BAND_MM * _px_per_mm(cdict, z_chain)
        # Profil silüetinin burun ucu tepe noktası (nasion-subnasale aralığında en ileri X ve onun Y satırı)
        ends_px, _ = _project_np(v_base_np[[lms_idx["nasion"], lms_idx["subnasale"]]], cdict)
        y_lo = float(min(ends_px[0, 1], ends_px[1, 1]))
        y_hi = float(max(ends_px[0, 1], ends_px[1, 1]))
        tip_band_Lo = y_lo + 0.35 * (y_hi - y_lo)
        tip_rows = [(y, x) for y, x in cx_map.items() if tip_band_Lo <= y <= y_hi]
        tip_xy_t = None
        if len(tip_rows) >= 5:
            ty, tx = max(tip_rows, key=lambda yx: yx[1] if is_right else -yx[1])
            tip_xy_t = torch.tensor([float(tx), float(ty)], dtype=torch.float32, device=device)
        prof_cache.append((is_right, kt, rt, tt, diag, cx_map, band_px, tip_xy_t))

    for _ in range(iters):
        opt.zero_grad()
        # tanh ile yumuşak ±15 mm sınırı + 2-halka sıfır kenar zarfı
        delta = offset(raw_delta)
        v_cur = v_base_t + delta

        loss = torch.zeros((), dtype=torch.float32, device=device)

        # Terim 1: Çok açılı yoğun burun noktaları (çapraz MediaPipe görünümleri ayrı kolumella hedefiyle)
        if obs_cam_cache:
            tri_v = v_cur[faces_t[nose_f_idx]]  # (Kn, 3, 3)
            pts_nose_3d = torch.einsum("kij,ki->kj", tri_v, nose_bary)
            pts_nose_obl_3d = (
                torch.einsum("kij,ki->kj", v_cur[faces_t[nose_f_idx_obl]], nose_bary_obl)
                if has_obl_obs
                else pts_nose_3d
            )
            lm_loss = torch.zeros((), dtype=torch.float32, device=device)
            lm_w_sum = 0.0
            for kt, rt, tt, diag, tgt, sel_t, is_obl, obs_w in obs_cam_cache:
                pts_src = pts_nose_obl_3d if is_obl else pts_nose_3d
                c_pts = pts_src[sel_t] @ rt.T + tt
                px = (c_pts @ kt.T)[:, :2] / c_pts[:, 2:3].clamp(min=1e-4)
                lm_loss = lm_loss + obs_w * f_nn.huber_loss(px / diag, tgt / diag, delta=0.015)
                lm_w_sum += obs_w
            loss = loss + 1.4 * (lm_loss / max(lm_w_sum, 1e-6))

        # Terim 2: ±90° profil silüeti (burun kökü/sırtı + uç/infratip yuvarlaklığı + tepe çıkıklığı).
        if prof_cache:
            p_loss = torch.zeros((), dtype=torch.float32, device=device)
            chain_3d = v_cur[chain_t]
            infra_pt = (1.0 - PROF_INFRA_FRAC) * v_cur[lms_idx["pronasale"]] + PROF_INFRA_FRAC * v_cur[
                lms_idx["columella_point"]
            ]
            dorsum_ends = torch.stack([v_cur[lms_idx["nasion"]], infra_pt], dim=0).detach()
            prn_3d = v_cur[lms_idx["pronasale"]].view(1, 3)
            for is_right, kt, rt, tt, diag, cx_map, band_px, tip_xy_t in prof_cache:
                c_pts = chain_3d @ rt.T + tt
                px = (c_pts @ kt.T)[:, :2] / c_pts[:, 2:3].clamp(min=1e-4)
                e_pts = dorsum_ends @ rt.T + tt
                e_y = ((e_pts @ kt.T)[:, 1] / e_pts[:, 2].clamp(min=1e-4)).cpu().numpy()
                sel, tgt = _outermost_pairs(
                    px.detach().cpu().numpy(), is_right, cx_map, band_px, (float(e_y.min()), float(e_y.max()))
                )
                if len(sel):
                    sel_t = torch.as_tensor(sel, dtype=torch.long, device=device)
                    tx_t = torch.as_tensor(tgt, dtype=torch.float32, device=device)
                    p_loss = p_loss + f_nn.huber_loss(px[sel_t, 0] / diag, tx_t / diag, delta=0.012)
                if tip_xy_t is not None:
                    c_prn = prn_3d @ rt.T + tt
                    px_prn = (c_prn @ kt.T)[0, :2] / c_prn[0, 2].clamp(min=1e-4)
                    # Uç yatay çıkıklığını silüet tepesine tam oturt
                    p_loss = p_loss + 0.65 * f_nn.huber_loss(px_prn[0] / diag, tip_xy_t[0] / diag, delta=0.012)
            loss = loss + PROF_WEIGHT * (p_loss / float(len(prof_cache)))

        # Terim 3: Önden YOLO-seg burun kanadı genişliği (A4)
        if front_alar_span_px is not None and "front" in cam_by_view:
            kt, rt, tt, diag = cam_tensors(cam_by_view["front"])
            al_pts = v_cur[[lms_idx["alare_right"], lms_idx["alare_left"]]]
            c_pts = al_pts @ rt.T + tt
            px = (c_pts @ kt.T)[:, :2] / c_pts[:, 2:3].clamp(min=1e-4)
            tgt_x = torch.tensor(front_alar_span_px, dtype=torch.float32, device=device)
            loss = loss + 0.9 * f_nn.huber_loss(px[:, 0] / diag, tgt_x / diag, delta=0.015)

        # Terim 4: Diferansiyel Laplace yüzey pürüzsüzlüğü + yumuşak ofset cezası (kemer ve ucu bastırmasın)
        lap_reg = differential_laplacian_loss(v_cur, v_base_t, src_t, dst_t, deg_t, vertex_weights=lap_w_t)
        mag_reg = (delta**2).mean()
        loss = loss + 125.0 * lap_reg + 3.0 * mag_reg

        # Terim 5: üst dudak subnasale'nin yer değiştirmesini sönüm ağırlığıyla izler (subnasale'ye geri etki
        # yok: detach). Laplace tek başına bunu 90 adımda dudağa yayamıyor.
        if len(lip_ids_np):
            follow = delta[lip_ids_t] - lip_f_t * delta[lms_idx["subnasale"]].detach()
            loss = loss + UPPER_LIP_FOLLOW * ((follow / 1e-3) ** 2).sum(dim=1).mean()

        loss.backward()
        opt.step()

    with torch.no_grad():
        delta_final = offset(raw_delta)
        v_refined = (v_base_t + delta_final).detach().cpu().numpy().astype(np.float32)
    if UNFOLD_MAX_ITER > 0:
        v_refined, n_left, n_iter = _unfold_flipped(
            v_base_np, v_refined, faces, envelope_np, max_iter=UNFOLD_MAX_ITER
        )
        if n_iter:
            log.info("ters üçgen onarımı: %d yineleme, kalan %d", n_iter, n_left)

    err_after_list = [
        e
        for (_, is_r, c_al, cx_map) in profile_targets
        if (e := _measure_profile_contour_error_mm(v_refined, chain_idx_np, c_al, cx_map, is_r)) is not None
    ]
    err_after = float(np.mean(err_after_list)) if err_after_list else None

    # Emniyet: anatomik olarak saçma ya da silüete daha kötü uyan sonuç atılır, oturtma burnu kalır
    angle = _nasolabial_deg(v_refined, lms_idx)
    worse = err_before is not None and err_after is not None and err_after > err_before + 0.5
    if not (NASOLABIAL_RANGE_DEG[0] <= angle <= NASOLABIAL_RANGE_DEG[1]) or worse:
        log.warning(
            "burun ince ayarı reddedildi (nazolabial %.0f°, kontur %s -> %s mm); oturtma burnu kullanılıyor",
            angle,
            f"{err_before:.2f}" if err_before is not None else "N/A",
            f"{err_after:.2f}" if err_after is not None else "N/A",
        )
        return NoseRefineResult(
            vertices=v_base_np,
            cameras=[dict(c) for c in fit.cameras],
            contour_error_before_mm=err_before,
            contour_error_after_mm=err_before,
            all_cameras={k: dict(c) for k, c in fit.all_cameras.items()},
            estimated_views=list(fit.estimated_views),
            accepted=False,
            profiles_used=profiles_used,
        )

    updated_photo_cams = [cam_by_view[c["view"]] for c in fit.cameras]
    log.info(
        "Burun ince ayarı bitti: profil kontur hatası %s -> %s mm",
        f"{err_before:.2f}" if err_before is not None else "N/A",
        f"{err_after:.2f}" if err_after is not None else "N/A",
    )

    return NoseRefineResult(
        vertices=v_refined,
        cameras=updated_photo_cams,
        contour_error_before_mm=err_before,
        contour_error_after_mm=err_after,
        all_cameras={k: cam_by_view.get(k, c) for k, c in fit.all_cameras.items()},
        estimated_views=list(fit.estimated_views),
        profiles_used=profiles_used,
    )
