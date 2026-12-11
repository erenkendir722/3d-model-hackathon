"""Çok açılı FLAME oturtma, iris metrik kalibrasyonu ve kanonik hizalama. Sahip: Ayhan.

Girdi:
    images: alan -> LoadedImage (front, right45, left45 ve isteğe bağlı right90, left90)
    observations: alan -> FaceObservation
    video_frames: isteğe bağlı VideoFrame / RGB dizisi listesi (+5 video bonusu)
Çıktı:
    FitResult:
        vertices: (5023, 3) float32 metre, kanonik çerçevede (+Y yukarı, +Z ileri, +X kişinin solu)
        faces: (9976, 3) int64
        cameras: list[dict] OpenCV kuralında (texture/projection.py Camera.from_dict ile %100 uyumlu)
        all_cameras: video kareleri dahil tüm kameralar; video kamerası adı "video_<i>"
            (i = video_frames sırası, orkestratörün ctx.video_frames sırasıyla aynı)
        pivot: nasion, pronasale, subnasale (metre). Burun ince ayarından sonra flame_pivot() ile tazelenir.
        video_views_used: oturtmaya katılan video kare sayısı
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.pipeline import export, landmarks
from app.pipeline.flame.embedding import (
    CONTOUR_MP_SET,
    LandmarkEmbedding,
    find_anatomical_flame_vertices,
    flame_pivot,
    is_oblique_observation,
    load_mp_flame_embedding,
)
from app.pipeline.flame.model import load_flame_data, load_flame_model
from app.pipeline.io import LoadedImage

log = logging.getLogger(__name__)

# Oturtma ve ince ayar BURUN_DEVICE'tan bağımsız CPU'da koşar: binlerce küçük işlem GPU'da çekirdek başlatma
# maliyetine boğuluyor. RTX 4060'ta ölçüm (takım, 5 foto + video): oturtma CPU 2,4 sn / CUDA 5,1 sn.
FITTING_DEVICE = "cpu"
VIDEO_VIEW_WEIGHT = 0.75  # video karesi görünümünün toplam kayıptaki payı (fotoğraf = 1.0)
# İris ölçek terimi yalnız öne yakın fotoğraflarda (çaprazda iris kısalır ve kapakla örtülür)
IRIS_MAX_YAW = 20.0
# İris düzlemi göz küresi merkezinin (FLAME eklem 3/4) ~9 mm önündedir
IRIS_PLANE_OFFSET_M = 0.009

# İnsan kornea/iris yatay-dikey ortalama metrik çapı: 11.7 mm (0.0117 m)
HUMAN_IRIS_DIAMETER_M = 0.0117

# Oturtmada etkin FLAME şekil bileşeni sayısı ve bileşen başına öncül ağırlığı (β ~ N(0, 1): FLAME'in PCA
# bileşenleri birim varyanslı). Öncül toplamla yazılır ki bileşen sayısı değişince ilk bileşenlerin çekimi
# değişmesin (eski yazım 1,4e-4 · ort(β²) idi, 100 bileşende aynısı). Faz 1.4 (10 Aralık, Set B): 100 → 300
# bileşen yüz noktası 1,68 → 1,63 mm, kanat 1,25 → 1,12 mm, profil 1,24 → 1,23 mm, keskinlik 0,891 → 0,894;
# burun genişliği 0,95 → 1,11 mm. Oturtma ~0,2 sn uzar.
FIT_SHAPE_COMPONENTS = 300
SHAPE_PRIOR_PER_COMPONENT = 1.4e-6

# Video karelerinden seçilecek hedef yaw açı kutuları (derece)
_VIDEO_YAW_BINS: tuple[tuple[str, float, float], ...] = (
    ("vid_r25", 16.0, 34.0),
    ("vid_l25", -34.0, -16.0),
    ("vid_r45", 35.0, 58.0),
    ("vid_l45", -58.0, -35.0),
    ("vid_r65", 59.0, 82.0),
    ("vid_l65", -82.0, -59.0),
    ("vid_0", -12.0, 12.0),
)


@dataclass
class ViewData:
    """Oturtmaya giren tek bir fotoğraf ya da video görünümü."""

    name: str
    is_photo_slot: bool
    width: int
    height: int
    focal_init: float
    obs: landmarks.FaceObservation
    rvec_init: np.ndarray  # (3,) float64 OpenCV
    tvec_init: np.ndarray  # (3,) float64 OpenCV
    vis_weights: np.ndarray  # (K,) float32 görünürlük maskeli nokta ağırlıkları
    bbox_diag_px: float
    # Görünümün toplam kayıptaki payı. Nokta ağırlıkları görünüm içinde normalize edildiği için (kayıp kendi
    # ağırlık toplamına bölünür) görünüm ağırlığı ancak burada, kaybın dışında etkili olur.
    view_weight: float = 1.0


@dataclass
class FitResult:
    """Çok açılı FLAME oturtma çıktısı."""

    vertices: np.ndarray  # (5023, 3) float32, metre, kanonik çerçeve
    faces: np.ndarray  # (9976, 3) int64
    cameras: list[dict[str, Any]]  # yalnız fotoğraf alanlarının kameraları (doku + bindirme için)
    all_cameras: dict[str, dict[str, Any]] = field(default_factory=dict)  # video kameraları dahil
    pivot: dict[str, list[float]] = field(default_factory=dict)
    scale_factor: float = 1.0
    reproj_error_px: float = 0.0
    video_views_used: int = 0
    # Kamerası yüz noktasıyla değil varsayımla (kanonik ±90°) kurulan görünümler: doku bunlara güvenmemeli
    estimated_views: list[str] = field(default_factory=list)
    # True: hiçbir görünümde PnP tutmadı, ortalama FLAME şablonu döndü (kişiye özgü değil; AVERAGE_FACE)
    used_template: bool = False
    # FLAME'in kendi çerçevesinden kanonik çerçeveye dönme (3×3): v_kanonik = (ölçek · v_FLAME − merkez) @ R.T.
    # FLAME uzayında tanımlı yer değiştirmeler (ör. kapak modları, eyelids.py) böyle taşınır. Şablonda None.
    frame_rotation: np.ndarray | None = None
    # Oturtmanın şekil katsayıları β (FLAME şekil bileşeni sayısı kadar; etkin olmayanlar 0). Taramaya kayıt
    # (scan/register.py) şekil öncülünü bunlara göre yazar. Şablonda None.
    shape_params: np.ndarray | None = None


def _initial_focal_px(width: int, height: int, focal_35mm: float | None) -> float:
    long_edge = float(max(width, height))
    if focal_35mm and 14.0 <= focal_35mm <= 120.0:
        return float(focal_35mm) * long_edge / 36.0
    # Telefon ön/arka kameraları için tipik 26-28mm eşdeğeri (~0.78 * uzun kenar)
    return 0.78 * long_edge


def _camera_matrix(focal: float, width: int, height: int) -> np.ndarray:
    return np.array(
        [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _solve_view_pnp(
    template_pts_3d: np.ndarray,
    template_normals: np.ndarray,
    emb: LandmarkEmbedding,
    obs: landmarks.FaceObservation,
    width: int,
    height: int,
    focal: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Tek görünüm için cv2.solvePnP ile başlangıç (rvec, tvec) ve görünürlük ağırlıklarını bulur."""
    import cv2

    # YOLO-pose gözleminde yalnız 18 nokta geçerli (geri kalanı NaN): PnP ve ağırlıklar bu maskeyle süzülür
    valid = obs.valid[emb.mp_indices] if obs.valid is not None else np.ones(len(emb.mp_indices), dtype=bool)
    if int(valid.sum()) < 6:
        return None
    pts_2d = np.nan_to_num(obs.landmarks_px[emb.mp_indices].astype(np.float64))
    pts_3d = template_pts_3d.astype(np.float64)
    k_mat = _camera_matrix(focal, width, height)

    # İlk PnP çözümü (tüm geçerli gömülü noktalarla)
    ok, rvec, tvec = cv2.solvePnP(
        pts_3d[valid],
        pts_2d[valid],
        k_mat,
        None,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok:
        return None
    ok, rvec, tvec = cv2.solvePnP(
        pts_3d[valid],
        pts_2d[valid],
        k_mat,
        None,
        rvec=rvec,
        tvec=tvec,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or float(tvec[2, 0]) <= 0.08 or float(tvec[2, 0]) >= 5.0:
        return None

    rot, _ = cv2.Rodrigues(rvec)
    cam_center = -rot.T @ tvec.reshape(3)
    view_dirs = cam_center[None, :] - pts_3d
    view_dirs /= np.maximum(np.linalg.norm(view_dirs, axis=1, keepdims=True), 1e-9)
    ndotv = np.einsum("ij,ij->i", template_normals, view_dirs)

    # PLAN.md §3: Kameraya arkası dönük kontur noktaları maskelenir (normal · görüş < 0)
    vis_w = emb.weights.copy()
    for i, mp_idx in enumerate(emb.mp_indices):
        if (int(mp_idx) in CONTOUR_MP_SET and ndotv[i] < 0.10) or ndotv[i] < -0.15:
            vis_w[i] = 0.0
    vis_w[~valid] = 0.0

    # Görünür noktalarla PnP'yi bir kez daha cilala
    active = vis_w > 0.0
    if int(active.sum()) >= 8:
        ok2, rvec2, tvec2 = cv2.solvePnP(
            pts_3d[active],
            pts_2d[active],
            k_mat,
            None,
            rvec=rvec,
            tvec=tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok2 and 0.08 < float(tvec2[2, 0]) < 5.0:
            rvec, tvec = rvec2, tvec2

    return rvec.reshape(3), tvec.reshape(3), vis_w


def select_video_observations(
    video_frames: list[Any],
    max_bins: int = 7,
) -> list[tuple[str, tuple[int, int], landmarks.FaceObservation]]:
    """Video karelerinden yaw kutularına (0°, ±25°, ±45°, ±65°) düşen en net kareleri seçer.

    Dönen ad "video_<i>"dir (i = video_frames içindeki sıra): orkestratör kareyi bu addan bulur.
    """
    if not video_frames:
        return []

    best_by_bin: dict[str, tuple[float, int, tuple[int, int], landmarks.FaceObservation]] = {}
    for frame_idx, item in enumerate(video_frames):
        rgb = item.rgb if hasattr(item, "rgb") else item
        sharp = float(getattr(item, "sharpness", 100.0))
        if rgb is None or not isinstance(rgb, np.ndarray):
            continue
        obs = landmarks.detect(rgb)
        if obs is None or obs.face_count > 1:
            continue
        h, w = rgb.shape[:2]
        for bname, y_lo, y_hi in _VIDEO_YAW_BINS:
            if y_lo <= obs.yaw <= y_hi:
                prev = best_by_bin.get(bname)
                if prev is None or sharp > prev[0]:
                    best_by_bin[bname] = (sharp, frame_idx, (w, h), obs)
                break

    out: list[tuple[str, tuple[int, int], landmarks.FaceObservation]] = []
    for _, frame_idx, wh, obs in list(best_by_bin.values())[:max_bins]:
        out.append((f"video_{frame_idx}", wh, obs))
    return out


def _canonicalize_mesh_and_cameras(
    vertices: np.ndarray,
    j_regressor: np.ndarray,
    lms_idx: dict[str, int],
    raw_cams: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, dict[str, dict[str, Any]], np.ndarray]:
    """Mesh'i kanonik çerçeveye (+Y yukarı, +Z ileri, +X kişinin solu) hizalar ve kameraları günceller.
    Dönen: (kanonik vertex'ler, kameralar, R_align).

    Önemli Matematiksel İnvaryant:
        V_yeni = (V_eski - c) @ R_align.T  ise
        R_cam_yeni = R_cam_eski @ R_align.T,  t_cam_yeni = t_cam_eski + R_cam_eski @ c
        böylece R_cam_yeni @ V_yeni + t_cam_yeni == R_cam_eski @ V_eski + t_cam_eski Birebir Korunur!
    """
    joints = j_regressor @ vertices  # 3: sol göz (+X), 4: sağ göz (-X)
    eye_left = joints[3].astype(np.float64)
    eye_right = joints[4].astype(np.float64)

    # Roll ve Yaw: sağ gözden sol göze giden vektör tam +X ekseni olmalı
    x_axis = eye_left - eye_right
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-9)

    # Yukarı eksen (+Y): çene/subnasale'den nasion/glabella'ya giden vektör, X'e dikleştirilmiş
    up_approx = vertices[lms_idx["glabella"]].astype(np.float64) - vertices[lms_idx["subnasale"]].astype(
        np.float64
    )
    # Yaklaşık Frankfort düzlemi: burun kökü-göz merkezi ile kulak/kafa arkası dengesi için ~4° doğal eğim düzeltmesi
    y_axis = up_approx - np.dot(up_approx, x_axis) * x_axis
    y_axis /= max(float(np.linalg.norm(y_axis)), 1e-9)

    z_axis = np.cross(x_axis, y_axis)
    z_axis /= max(float(np.linalg.norm(z_axis)), 1e-9)
    y_axis = np.cross(z_axis, x_axis)

    # Güvence: burun ucu göz ortasının önünde (+Z) olmalı. Göz sırası ters çıkarsa (eklem 3/4 karışırsa) çerçeve
    # Y etrafında 180° çevrilir: dönme kalır (det = +1), yansıma olmaz.
    mid_eyes = 0.5 * (eye_left + eye_right)
    if float((vertices[lms_idx["pronasale"]].astype(np.float64) - mid_eyes) @ z_axis) < 0.0:
        log.warning("kanonik hizada burun arkada kaldı (göz sırası ters?); çerçeve 180° çevriliyor")
        x_axis, z_axis = -x_axis, -z_axis

    r_align = np.stack([x_axis, y_axis, z_axis], axis=0)  # (3, 3): satırlar yeni eksenler

    # Orijin: göz orta noktası X=0'da, kafa merkezi FLAME orijinine yakın
    center = np.array([mid_eyes[0], mid_eyes[1] - 0.032, mid_eyes[2] - 0.038], dtype=np.float64)

    v_canon = ((vertices.astype(np.float64) - center[None, :]) @ r_align.T).astype(np.float32)

    updated_cams: dict[str, dict[str, Any]] = {}
    for name, cdict in raw_cams.items():
        r_old = np.asarray(cdict["R"], dtype=np.float64)
        t_old = np.asarray(cdict["t"], dtype=np.float64).reshape(3)
        r_new = r_old @ r_align.T
        t_new = t_old + r_old @ center
        updated_cams[name] = {
            "view": cdict["view"],
            "K": cdict["K"],
            "R": r_new.tolist(),
            "t": t_new.tolist(),
            "width": cdict["width"],
            "height": cdict["height"],
        }

    return v_canon, updated_cams, r_align


def fit_multiview(
    images: dict[str, LoadedImage],
    observations: dict[str, landmarks.FaceObservation | None] | None = None,
    video_frames: list[Any] | None = None,
    n_shape: int | None = None,
    n_expr: int = 20,
    stage1_iters: int = 120,
    stage2_iters: int = 180,
) -> FitResult:
    """3-5 fotoğraf (+ isteğe bağlı video kareleri) üzerinden kişiye özgü metrik FLAME kafası oturtur."""
    import cv2
    import torch

    from app.pipeline.fitting.losses import project_points_torch, weighted_huber_reprojection_loss

    device_str = FITTING_DEVICE
    flame_data = load_flame_data()
    n_shape_req = FIT_SHAPE_COMPONENTS if n_shape is None else n_shape
    flame_model = load_flame_model(device=device_str, n_shape=max(n_shape_req, 100))
    emb = load_mp_flame_embedding()
    lms_idx = find_anatomical_flame_vertices()

    v_temp = flame_data.v_template
    faces = flame_data.faces
    v_normals = export.vertex_normals(v_temp, faces)
    emb_obl = emb.for_view(oblique=True)
    emb_pts_init = emb.evaluate_numpy(v_temp, faces)
    emb_normals_init = emb.evaluate_numpy(v_normals, faces)
    emb_normals_init /= np.maximum(np.linalg.norm(emb_normals_init, axis=1, keepdims=True), 1e-9)
    emb_pts_obl_init = emb_obl.evaluate_numpy(v_temp, faces)
    emb_normals_obl_init = emb_obl.evaluate_numpy(v_normals, faces)
    emb_normals_obl_init /= np.maximum(np.linalg.norm(emb_normals_obl_init, axis=1, keepdims=True), 1e-9)

    def _pnp_for_obs(ob: landmarks.FaceObservation, w_px: int, h_px: int, focal_px: float) -> Any:
        if is_oblique_observation(ob):
            return _solve_view_pnp(emb_pts_obl_init, emb_normals_obl_init, emb_obl, ob, w_px, h_px, focal_px)
        return _solve_view_pnp(emb_pts_init, emb_normals_init, emb, ob, w_px, h_px, focal_px)

    obs_map: dict[str, landmarks.FaceObservation] = {}
    if observations is not None:
        for k, ob in observations.items():
            if ob is not None:
                obs_map[k] = ob
    # Hiç verilmeyen alan aranır. None gelen alanda çağıran MediaPipe'ı denedi ya da hata aldı: ön/45° yeniden
    # aranmaz, profilde yalnız YOLO-pose yedeği denenir (çağıran düz detect kullandıysa yedek hiç denenmemiştir).
    for slot, img in images.items():
        if slot in obs_map:
            continue
        searched = observations is not None and slot in observations
        if searched and slot not in landmarks.PROFILE_SLOTS:
            continue
        try:
            det = (
                landmarks.detect_pose_fallback(img.rgb)
                if searched
                else landmarks.detect_with_fallback(img.rgb, slot)
            )
        except Exception:
            log.exception("yüz noktası araması başarısız, görünüm atlanıyor: %s", slot)
            continue
        if det is not None:
            obs_map[slot] = det

    views: list[ViewData] = []
    for slot, img in images.items():
        ob = obs_map.get(slot)
        if ob is None:
            continue
        h, w = img.rgb.shape[:2]
        f_init = _initial_focal_px(w, h, img.focal_35mm)
        pnp = _pnp_for_obs(ob, w, h, f_init)
        if pnp is None:
            log.warning("PnP başlatılamadı, görünüm atlanıyor: %s", slot)
            continue
        rv, tv, vw = pnp
        bx1, by1, bx2, by2 = ob.face_bbox
        diag = math.hypot(max(bx2 - bx1, 32.0), max(by2 - by1, 32.0))
        views.append(ViewData(slot, True, w, h, f_init, ob, rv, tv, vw, diag))

    # Video karelerinden ek açı gözlemleri (+5 bonus)
    vid_used = 0
    if video_frames:
        for vname, (vw_px, vh_px), v_obs in select_video_observations(video_frames):
            f_v = _initial_focal_px(vw_px, vh_px, None)
            pnp = _pnp_for_obs(v_obs, vw_px, vh_px, f_v)
            if pnp is None:
                continue
            rv, tv, vis_w = pnp
            bx1, by1, bx2, by2 = v_obs.face_bbox
            diag = math.hypot(max(bx2 - bx1, 32.0), max(by2 - by1, 32.0))
            # Video kareleri yardımcı gözlemdir: toplam kayıpta fotoğrafın 0.75'i
            views.append(ViewData(vname, False, vw_px, vh_px, f_v, v_obs, rv, tv, vis_w, diag, VIDEO_VIEW_WEIGHT))
            vid_used += 1

    # Yedek yol: hiçbir görünümde PnP tutmadıysa ortalama FLAME + ön varsayılan kamera döndür (asla çökmez!)
    if not views:
        log.warning("Hiçbir görünümde yüz oturtulamadı; ortalama FLAME şablonuna düşülüyor.")
        front_im = images.get("front") or next(iter(images.values()))
        fh, fw = front_im.rgb.shape[:2]
        f_def = _initial_focal_px(fw, fh, front_im.focal_35mm)
        fallback_cam = {
            "view": "front",
            "K": _camera_matrix(f_def, fw, fh).tolist(),
            "R": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
            "t": [0.0, 0.0, 0.50],
            "width": fw,
            "height": fh,
        }
        # all_cameras da dolu olmalı: doku kameraları buradan alır (yedek yolda yalnız ön kamera)
        return FitResult(
            vertices=v_temp.copy(),
            faces=faces,
            cameras=[fallback_cam],
            all_cameras={"front": fallback_cam},
            pivot=flame_pivot(v_temp),
            estimated_views=["front"],
            used_template=True,
        )

    device = torch.device(device_str)
    faces_t = torch.tensor(faces, dtype=torch.long, device=device)

    n_sh = min(n_shape_req, flame_model.n_shape)
    betas = torch.zeros((1, flame_model.n_shape), dtype=torch.float32, device=device, requires_grad=True)
    psi = torch.zeros((1, max(flame_model.n_expr, 1)), dtype=torch.float32, device=device, requires_grad=True)
    jaw = torch.zeros((1, 3), dtype=torch.float32, device=device, requires_grad=True)
    log_scale = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)

    rvecs = [torch.tensor(vd.rvec_init, dtype=torch.float32, device=device, requires_grad=True) for vd in views]
    tvecs = [torch.tensor(vd.tvec_init, dtype=torch.float32, device=device, requires_grad=True) for vd in views]
    log_f_deltas = [
        torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True) for _ in views
    ]

    targets_2d = [
        torch.tensor(np.nan_to_num(vd.obs.landmarks_px[emb.mp_indices]), dtype=torch.float32, device=device)
        for vd in views
    ]
    weights_t = [torch.tensor(vd.vis_weights, dtype=torch.float32, device=device) for vd in views]

    # Döngüde değişmeyen tensörler bir kez kurulur (GPU'da her iterasyonda küçük kopya/çekirdek maliyeti olmasın).
    # K = k_fixed + f · f_mask: odak türevlenebilir kalır, cx/cy sabit.
    k_init = [
        torch.tensor(_camera_matrix(vd.focal_init, vd.width, vd.height), dtype=torch.float32, device=device)
        for vd in views
    ]
    f_mask = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    k_fixed = [k * (1.0 - f_mask) for k in k_init]

    obl_flags = [is_oblique_observation(vd.obs) for vd in views]
    has_obl = any(obl_flags)

    # Aşama 1: Kamera pozlarını (R, t) ortak şablonda oturt (şablon sabit: noktaları bir kez hesaplanır)
    with torch.no_grad():
        v_tmpl, _ = flame_model()
        pts3d_tmpl = emb.evaluate_torch(v_tmpl[0], faces_t)
        pts3d_tmpl_obl = emb.evaluate_torch(v_tmpl[0], faces_t, oblique=True) if has_obl else pts3d_tmpl
    opt1 = torch.optim.Adam([*rvecs, *tvecs], lr=0.02)
    for _ in range(stage1_iters):
        opt1.zero_grad()
        loss = torch.zeros((), dtype=torch.float32, device=device)
        for vi, vd in enumerate(views):
            pts_v = pts3d_tmpl_obl if obl_flags[vi] else pts3d_tmpl
            pred_px, _ = project_points_torch(pts_v, rvecs[vi], tvecs[vi], k_init[vi])
            loss = loss + vd.view_weight * weighted_huber_reprojection_loss(
                pred_px, targets_2d[vi], weights_t[vi], vd.bbox_diag_px
            )
        loss.backward()
        opt1.step()

    # Aşama 2: Ortak şekil β + ifade ψ + çene + iris ölçeği + kamera ince ayarı
    opt2 = torch.optim.Adam(
        [
            {"params": [betas], "lr": 0.035},
            {"params": [psi, jaw], "lr": 0.015},
            {"params": [log_scale, *log_f_deltas], "lr": 0.005},
            {"params": [*rvecs, *tvecs], "lr": 0.006},
        ]
    )

    beta_mask = torch.zeros((1, flame_model.n_shape), dtype=torch.float32, device=device)
    beta_mask[:, :n_sh] = 1.0

    for _ in range(stage2_iters):
        opt2.zero_grad()
        # Yalnız ilk n_sh ve n_ex bileşeni aktif tut (±3σ anatomik sınır)
        b_masked = betas.clamp(-3.0, 3.0) * beta_mask
        e_Use = psi[:, : flame_model.n_expr] if flame_model.n_expr > 0 else None

        scale = torch.exp(log_scale.clamp(-0.18, 0.18))
        v_raw, joints_raw = flame_model(shape_params=b_masked, expr_params=e_Use, jaw_pose=jaw.clamp(-0.15, 0.35))
        v_scaled = v_raw[0] * scale
        j_scaled = joints_raw[0] * scale
        pts3d = emb.evaluate_torch(v_scaled, faces_t)
        pts3d_obl = emb.evaluate_torch(v_scaled, faces_t, oblique=True) if has_obl else pts3d

        reproj_total = torch.zeros((), dtype=torch.float32, device=device)
        iris_loss = torch.zeros((), dtype=torch.float32, device=device)
        iris_terms = 0

        for vi, vd in enumerate(views):
            f_cur = vd.focal_init * torch.exp(log_f_deltas[vi].clamp(-0.20, 0.20))[0]
            k_t = k_fixed[vi] + f_cur * f_mask
            pred_px, _ = project_points_torch(pts3d_obl if obl_flags[vi] else pts3d, rvecs[vi], tvecs[vi], k_t)
            reproj_total = reproj_total + vd.view_weight * weighted_huber_reprojection_loss(
                pred_px, targets_2d[vi], weights_t[vi], vd.bbox_diag_px
            )

            # İris 11.7 mm metrik ölçek terimi: her göz kendi derinliğiyle (eklem 4 = kişinin sağ gözü, 3 = sol)
            if vd.is_photo_slot and abs(vd.obs.yaw) <= IRIS_MAX_YAW:
                _, eye_z = project_points_torch(j_scaled[3:5], rvecs[vi], tvecs[vi], k_t)
                for meas, z_eye in zip(vd.obs.iris_diameters_px, (eye_z[1], eye_z[0]), strict=True):
                    if not meas:
                        continue
                    pred_iris_px = f_cur * HUMAN_IRIS_DIAMETER_M / (z_eye - IRIS_PLANE_OFFSET_M).clamp(min=0.15)
                    iris_loss = iris_loss + ((pred_iris_px - float(meas)) / float(meas)) ** 2
                    iris_terms += 1

        reproj_mean = reproj_total / sum(vd.view_weight for vd in views)
        # Normalize Huber kaybı ~1e-4 mertebesindedir: eski 4e-4/aktif-β iken şekil mean face'e kilitleniyordu.
        # 1.4e-4 ile FLAME PCA şekli (burun kemeri, kafa/kulak derinliği, çene) bozulmadan kişiye oturur.
        reg_shape = SHAPE_PRIOR_PER_COMPONENT * (b_masked[:, : max(n_sh, 1)] ** 2).sum()
        reg_expr = 8.0e-3 * (psi**2).mean() + 2.5e-2 * (jaw**2).mean()
        # Ölçeği iris belirler; şablona çekme zayıf (2e-2 iken ölçek 1.00-1.01'de kilitli kalıyordu)
        reg_scale = 2.0e-3 * (log_scale**2).mean() + 1.5e-2 * torch.stack(log_f_deltas).pow(2).mean()
        reg_iris = (0.08 * iris_loss / float(iris_terms)) if iris_terms > 0 else 0.0

        total_loss = reproj_mean + reg_shape + reg_expr + reg_scale + reg_iris
        total_loss.backward()
        opt2.step()

    # Çıktı mesh'i: nötr ifade ve kapalı çene (psi=0, jaw=0) ile üretilir ki cerrahi simülasyon nötr kafada yapılsın.
    # Kameralar ifadeli mesh'le birlikte bulunur ve yeniden çözülmez (Faz 1.4, 10 Aralık): Set A çekiminde
    # |ψ| ≤ 0,006, çene ≤ 0,016 rad. Nötr mesh'e göre yeniden çözmek (Adam ya da görünüm başına LM) Set B'de burun
    # ve yüz noktası ölçülerini iyileştirdi ama görünümler arası doku tutarlılığını bozdu: keskinlik 0,89 → 0,82.
    with torch.no_grad():
        b_final = betas.clamp(-3.0, 3.0).clone()
        if n_sh < b_final.shape[1]:
            b_final[:, n_sh:] = 0.0
        scale_val = float(torch.exp(log_scale.clamp(-0.18, 0.18)).item())
        v_neutral, _ = flame_model(shape_params=b_final)
        verts_fit = (v_neutral[0] * scale_val).detach().cpu().numpy().astype(np.float32)
        log.info(
            "oturtma ifadesi: |ψ| en çok %.3f, çene %.3f rad (çıktı nötr)",
            float(psi.abs().max()),
            float(jaw.abs().max()),
        )

        raw_cams: dict[str, dict[str, Any]] = {}
        err_px_list: list[float] = []
        v_fit_t = torch.tensor(verts_fit, device=device)
        pts3d_final = emb.evaluate_torch(v_fit_t, faces_t)
        pts3d_final_obl = emb.evaluate_torch(v_fit_t, faces_t, oblique=True) if has_obl else pts3d_final

        for vi, vd in enumerate(views):
            f_val = float(vd.focal_init * math.exp(float(log_f_deltas[vi].clamp(-0.20, 0.20).item())))
            rv_np = rvecs[vi].detach().cpu().numpy().astype(np.float64)
            tv_np = tvecs[vi].detach().cpu().numpy().astype(np.float64)
            rot_np, _ = cv2.Rodrigues(rv_np)
            k_np = _camera_matrix(f_val, vd.width, vd.height)

            k_t = torch.tensor(k_np, dtype=torch.float32, device=device)
            p_px, _ = project_points_torch(pts3d_final_obl if obl_flags[vi] else pts3d_final, rvecs[vi], tvecs[vi], k_t)
            active = weights_t[vi] > 0
            if active.any():
                d_px = torch.norm(p_px[active] - targets_2d[vi][active], dim=1).mean().item()
                err_px_list.append(float(d_px))

            raw_cams[vd.name] = {
                "view": vd.name,
                "K": k_np.tolist(),
                "R": rot_np.tolist(),
                "t": tv_np.tolist(),
                "width": vd.width,
                "height": vd.height,
            }

    v_canon, all_cams_canon, frame_rotation = _canonicalize_mesh_and_cameras(
        verts_fit, flame_data.j_regressor, lms_idx, raw_cams
    )

    # Profilde yüz noktası yoksa (MediaPipe ve YOLO-pose bulamadı), kanonik çerçevede ±90° kamera varsay.
    # Bu kamera tahminidir: estimated_views'e yazılır; ince ayar silüete ölçek + öteleme ile hizalar.
    estimated_views: list[str] = []
    for p_slot, az_deg in (("right90", 90.0), ("left90", -90.0)):
        if p_slot in images and p_slot not in all_cams_canon:
            estimated_views.append(p_slot)
            pim = images[p_slot]
            ph, pw = pim.rgb.shape[:2]
            pf = _initial_focal_px(pw, ph, pim.focal_35mm)
            # Ön kameradaki mesafeyi referans al
            ref_dist = 0.55
            if "front" in all_cams_canon:
                t_fr = np.asarray(all_cams_canon["front"]["t"], dtype=np.float64)
                ref_dist = float(np.linalg.norm(t_fr))
            az = math.radians(az_deg)
            # Kamera konumu: (-sin(az)*d, 0, cos(az)*d) -> OpenCV R, t
            c_pos = np.array([-math.sin(az) * ref_dist, 0.0, math.cos(az) * ref_dist], dtype=np.float64)
            fwd = -c_pos / np.linalg.norm(c_pos)  # +Z_cam (kameranın baktığı yön)
            up_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            right_cam = np.cross(fwd, up_w)
            right_cam /= np.linalg.norm(right_cam)
            down_cam = np.cross(fwd, right_cam)
            r_prof = np.stack([right_cam, down_cam, fwd], axis=0)
            t_prof = -r_prof @ c_pos
            all_cams_canon[p_slot] = {
                "view": p_slot,
                "K": _camera_matrix(pf, pw, ph).tolist(),
                "R": r_prof.tolist(),
                "t": t_prof.tolist(),
                "width": pw,
                "height": ph,
            }

    photo_cameras = [all_cams_canon[s] for s in images if s in all_cams_canon]
    pivot = flame_pivot(v_canon)
    mean_err = float(np.mean(err_px_list)) if err_px_list else 0.0
    log.info(
        "FLAME çok açılı oturtma tamam: %d görünüm (%d video), ort. hata=%.2f px, ölçek=%.3f",
        len(views),
        vid_used,
        mean_err,
        scale_val,
    )

    return FitResult(
        vertices=v_canon,
        faces=faces,
        cameras=photo_cameras,
        all_cameras=all_cams_canon,
        pivot=pivot,
        scale_factor=scale_val,
        reproj_error_px=mean_err,
        video_views_used=vid_used,
        estimated_views=estimated_views,
        frame_rotation=frame_rotation,
        shape_params=b_final[0].detach().cpu().numpy().astype(np.float64),
    )
