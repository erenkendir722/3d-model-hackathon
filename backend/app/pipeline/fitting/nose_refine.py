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
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.config import get_settings, resolve_device
from app.pipeline import landmarks
from app.pipeline.fitting.losses import (
    build_mesh_laplacian_indices,
    differential_laplacian_loss,
)
from app.pipeline.fitting.multiview_fit import FitResult
from app.pipeline.flame.embedding import (
    NOSE_MP_SET,
    build_nose_regions_proposal,
    find_anatomical_flame_vertices,
    load_mp_flame_embedding,
)
from app.pipeline.io import LoadedImage
from app.pipeline.segmentation import Masks, segment

log = logging.getLogger(__name__)

MAX_OFFSET_M = 0.012  # en fazla ±12 mm elastik ince ayar


@dataclass
class NoseRefineResult:
    """Burun ince ayarı çıktısı ve profil kontur hatası (mm)."""

    vertices: np.ndarray  # (5023, 3) float32, metre
    cameras: list[dict[str, Any]]
    contour_error_before_mm: float | None = None
    contour_error_after_mm: float | None = None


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


def _project_np(pts: np.ndarray, cam_dict: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    k_mat = np.asarray(cam_dict["K"], dtype=np.float64)
    r_mat = np.asarray(cam_dict["R"], dtype=np.float64)
    t_vec = np.asarray(cam_dict["t"], dtype=np.float64).reshape(3)
    cam_pts = pts.astype(np.float64) @ r_mat.T + t_vec
    z = np.maximum(cam_pts[:, 2], 1e-6)
    uvw = cam_pts @ k_mat.T
    return (uvw[:, :2] / z[:, None]).astype(np.float64), z


def _align_profile_camera_2d(
    vertices: np.ndarray,
    lms_idx: dict[str, int],
    cam_dict: dict[str, Any],
    contour_x: dict[int, float],
    is_right_profile: bool,
) -> dict[str, Any]:
    """Profil kamerasını burun DIŞI alın ve üst dudak/çene konturuna yatay öteleme ile hizalar."""
    anchor_vids = [lms_idx["glabella"], lms_idx["nasion"], lms_idx["labrale_superius"]]
    px, z = _project_np(vertices[anchor_vids], cam_dict)

    dx_samples: list[float] = []
    for (x_pred, y_pred) in px:
        yi = round(float(y_pred))
        if yi in contour_x:
            dx_samples.append(contour_x[yi] - x_pred)

    if not dx_samples:
        return cam_dict

    # Medyan piksel kaymasını kamera t_x ötelemesine çevir: dx_px ≈ f * dt_x / z
    dx_med = float(np.median(dx_samples))
    # Aşırı sıçramayı sınırla (en çok görüntünün %18'i)
    dx_med = float(np.clip(dx_med, -0.18 * cam_dict["width"], 0.18 * cam_dict["width"]))
    f_px = float(cam_dict["K"][0][0])
    z_med = float(np.median(z))
    dt_x = dx_med * z_med / max(f_px, 1.0)

    t_new = np.asarray(cam_dict["t"], dtype=np.float64).reshape(3).copy()
    t_new[0] += dt_x
    del is_right_profile
    return {**cam_dict, "t": t_new.tolist()}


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
) -> float | None:
    px, z = _project_np(vertices[chain_idx], cam_dict)
    f_px = float(cam_dict["K"][0][0])
    errs_mm: list[float] = []
    for (xp, yp), zp in zip(px, z, strict=False):
        yi = round(float(yp))
        if yi in contour_x:
            err_px = abs(xp - contour_x[yi])
            errs_mm.append((err_px * zp / max(f_px, 1.0)) * 1000.0)
    return float(np.mean(errs_mm)) if errs_mm else None


def refine_nose(
    fit: FitResult,
    images: dict[str, LoadedImage],
    observations: dict[str, landmarks.FaceObservation | None] | None = None,
    masks_by_slot: dict[str, Masks] | None = None,
    iters: int = 90,
) -> NoseRefineResult:
    """Oturtulmuş FLAME kafasının burun bölgesini çok açılı yoğun noktalar ve profil silüetiyle inceltir."""
    import torch
    import torch.nn.functional as f_nn

    device_str = resolve_device(get_settings().device)
    device = torch.device(device_str)

    v_base_np = fit.vertices.astype(np.float32).copy()
    faces = fit.faces
    n_verts = len(v_base_np)

    regions = build_nose_regions_proposal()["regions"]
    lms_idx = find_anatomical_flame_vertices()
    envelope_np = _build_two_ring_nose_envelope(faces, n_verts, regions["nose_all"])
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
            # Eğer bu profil görünümünde MediaPipe gözlemi yoksa kamerayı 2D silüetle hizala
            cam_aligned = cam_by_view[p_slot]
            if p_slot not in obs_map:
                cam_aligned = _align_profile_camera_2d(v_base_np, lms_idx, cam_aligned, contour_x, is_right)
                cam_by_view[p_slot] = cam_aligned
            profile_targets.append((p_slot, is_right, cam_aligned, contour_x))
        except Exception:
            log.exception("profil silüeti çıkarılamadı: %s", p_slot)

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
        for (_, _, c_al, cx_map) in profile_targets
        if (e := _measure_profile_contour_error_mm(v_base_np, chain_idx_np, c_al, cx_map)) is not None
    ]
    err_before = float(np.mean(err_before_list)) if err_before_list else None

    # Gözlem veya silüet yoksa dokunmadan dön
    has_obs = any(s in cam_by_view for s in obs_map)
    if not has_obs and not profile_targets and front_alar_span_px is None:
        updated_photo_cams = [cam_by_view[c["view"]] for c in fit.cameras]
        return NoseRefineResult(vertices=v_base_np, cameras=updated_photo_cams)

    v_base_t = torch.tensor(v_base_np, dtype=torch.float32, device=device)
    faces_t = torch.tensor(faces, dtype=torch.long, device=device)
    env_t = torch.tensor(envelope_np, dtype=torch.float32, device=device).unsqueeze(1)  # (5023, 1)

    src_i, dst_i, deg_inv = build_mesh_laplacian_indices(faces, n_verts)
    src_t = torch.tensor(src_i, dtype=torch.long, device=device)
    dst_t = torch.tensor(dst_i, dtype=torch.long, device=device)
    deg_t = torch.tensor(deg_inv, dtype=torch.float32, device=device)
    lap_w_t = torch.tensor((envelope_np > 0).astype(np.float32), device=device)

    raw_delta = torch.zeros((n_verts, 3), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([raw_delta], lr=0.0008)

    nose_mp_idx = emb.mp_indices[nose_emb_mask]
    nose_f_idx = torch.tensor(emb.face_indices[nose_emb_mask], dtype=torch.long, device=device)
    nose_bary = torch.tensor(emb.bary_coords[nose_emb_mask], dtype=torch.float32, device=device)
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
        tgt = torch.tensor(ob.landmarks_px[nose_mp_idx], dtype=torch.float32, device=device)
        obs_cam_cache.append((kt, rt, tt, diag, tgt))

    prof_cache = []
    for _, is_right, cdict, cx_map in profile_targets:
        kt, rt, tt, diag = cam_tensors(cdict)
        prof_cache.append((is_right, kt, rt, tt, diag, cx_map))

    for _ in range(iters):
        opt.zero_grad()
        # tanh ile yumuşak ±12 mm sınırı + 2-halka sıfır kenar zarfı
        delta = MAX_OFFSET_M * torch.tanh(raw_delta / MAX_OFFSET_M) * env_t
        v_cur = v_base_t + delta

        loss = torch.zeros((), dtype=torch.float32, device=device)

        # Terim 1: Çok açılı yoğun burun noktaları
        if obs_cam_cache:
            tri_v = v_cur[faces_t[nose_f_idx]]  # (Kn, 3, 3)
            pts_nose_3d = torch.einsum("kij,ki->kj", tri_v, nose_bary)
            lm_loss = torch.zeros((), dtype=torch.float32, device=device)
            for kt, rt, tt, diag, tgt in obs_cam_cache:
                c_pts = pts_nose_3d @ rt.T + tt
                px = (c_pts @ kt.T)[:, :2] / c_pts[:, 2:3].clamp(min=1e-4)
                lm_loss = lm_loss + f_nn.huber_loss(px / diag, tgt / diag, delta=0.015)
            loss = loss + 1.0 * (lm_loss / float(len(obs_cam_cache)))

        # Terim 2: ±90° profil silüet eğrisi uyumu
        if prof_cache:
            p_loss = torch.zeros((), dtype=torch.float32, device=device)
            chain_3d = v_cur[chain_t]
            for _, kt, rt, tt, diag, cx_map in prof_cache:
                c_pts = chain_3d @ rt.T + tt
                px = (c_pts @ kt.T)[:, :2] / c_pts[:, 2:3].clamp(min=1e-4)
                # Her omurga noktasının mevcut y satırındaki hedef silüet x'i ile yatay farkı
                y_np = px[:, 1].detach().cpu().numpy()
                valid_mask = []
                target_xs = []
                for yv in y_np:
                    yi = round(float(yv))
                    if yi in cx_map:
                        valid_mask.append(True)
                        target_xs.append(cx_map[yi])
                    else:
                        valid_mask.append(False)
                        target_xs.append(0.0)
                vm_t = torch.tensor(valid_mask, dtype=torch.bool, device=device)
                if vm_t.any():
                    tx_t = torch.tensor(target_xs, dtype=torch.float32, device=device)[vm_t]
                    p_loss = p_loss + f_nn.huber_loss(px[vm_t, 0] / diag, tx_t / diag, delta=0.012)
            loss = loss + 1.8 * (p_loss / float(len(prof_cache)))

        # Terim 3: Önden YOLO-seg burun kanadı genişliği (A4)
        if front_alar_span_px is not None and "front" in cam_by_view:
            kt, rt, tt, diag = cam_tensors(cam_by_view["front"])
            al_pts = v_cur[[lms_idx["alare_right"], lms_idx["alare_left"]]]
            c_pts = al_pts @ rt.T + tt
            px = (c_pts @ kt.T)[:, :2] / c_pts[:, 2:3].clamp(min=1e-4)
            tgt_x = torch.tensor(front_alar_span_px, dtype=torch.float32, device=device)
            loss = loss + 0.6 * f_nn.huber_loss(px[:, 0] / diag, tgt_x / diag, delta=0.015)

        # Terim 4: Diferansiyel Laplace yüzey pürüzsüzlüğü + küçük ofset cezası
        lap_reg = differential_laplacian_loss(v_cur, v_base_t, src_t, dst_t, deg_t, vertex_weights=lap_w_t)
        mag_reg = (delta**2).mean()
        loss = loss + 350.0 * lap_reg + 15.0 * mag_reg

        loss.backward()
        opt.step()

    with torch.no_grad():
        delta_final = MAX_OFFSET_M * torch.tanh(raw_delta / MAX_OFFSET_M) * env_t
        v_refined = (v_base_t + delta_final).detach().cpu().numpy().astype(np.float32)

    err_after_list = [
        e
        for (_, _, c_al, cx_map) in profile_targets
        if (e := _measure_profile_contour_error_mm(v_refined, chain_idx_np, c_al, cx_map)) is not None
    ]
    err_after = float(np.mean(err_after_list)) if err_after_list else None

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
    )
