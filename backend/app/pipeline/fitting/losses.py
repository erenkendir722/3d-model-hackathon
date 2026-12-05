"""FLAME oturtma ve burun ince ayarı için diferansiyellenebilir kayıp fonksiyonları. Sahip: Ayhan."""

from typing import Any

import numpy as np


def project_points_torch(points_3d: Any, rvec: Any, tvec: Any, k_mat: Any) -> tuple[Any, Any]:
    """(N, 3) dünya noktalarını OpenCV kamerasıyla (N, 2) piksele izdüşürür: X_cam = R @ X + t."""

    from app.pipeline.flame.model import _batch_rodrigues

    rot = _batch_rodrigues(rvec.view(1, 3))[0]  # (3, 3)
    cam_pts = points_3d @ rot.T + tvec.view(1, 3)
    z = cam_pts[:, 2].clamp(min=1e-4)
    uvw = cam_pts @ k_mat.T
    px = uvw[:, :2] / z.unsqueeze(1)
    return px, cam_pts[:, 2]


def weighted_huber_reprojection_loss(
    pred_px: Any,
    target_px: Any,
    weights: Any,
    norm_scale_px: float,
    delta: float = 0.025,
) -> Any:
    """Yüz boyutuyla normalize edilmiş ağırlıklı Huber 2D reprojeksiyon kaybı."""
    import torch.nn.functional as f_nn

    scale = max(float(norm_scale_px), 32.0)
    diff = (pred_px - target_px) / scale
    loss_per_coord = f_nn.huber_loss(diff, diff.new_zeros(diff.shape), reduction="none", delta=delta)
    loss_per_pt = loss_per_coord.sum(dim=1)
    w_sum = weights.sum().clamp(min=1e-6)
    return (loss_per_pt * weights).sum() / w_sum


def build_mesh_laplacian_indices(faces: np.ndarray, n_verts: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Üçgen ağ komşuluğundan tekbiçimli (uniform) Laplace operatörü için seyrek indisler üretir."""
    adj: list[set[int]] = [set() for _ in range(n_verts)]
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        adj[ia].update((ib, ic))
        adj[ib].update((ia, ic))
        adj[ic].update((ia, ib))

    src_list: list[int] = []
    dst_list: list[int] = []
    deg_inv: list[float] = []
    for vi, nbrs in enumerate(adj):
        if not nbrs:
            continue
        inv_d = 1.0 / float(len(nbrs))
        for nb in nbrs:
            src_list.append(vi)
            dst_list.append(nb)
            deg_inv.append(inv_d)

    return (
        np.array(src_list, dtype=np.int64),
        np.array(dst_list, dtype=np.int64),
        np.array(deg_inv, dtype=np.float32),
    )


def differential_laplacian_loss(
    v_current: Any,
    v_reference: Any,
    src_idx: Any,
    dst_idx: Any,
    deg_inv: Any,
    vertex_weights: Any | None = None,
) -> Any:
    """Diferansiyel Laplace kaybı: ||L(v_cur) - L(v_ref)||^2 — mevcut doğal yüzey eğriliğini korur."""
    import torch

    n_v = v_current.shape[0]
    mean_cur = torch.zeros_like(v_current)
    mean_ref = torch.zeros_like(v_reference)

    weighted_cur = v_current[dst_idx] * deg_inv.unsqueeze(1)
    weighted_ref = v_reference[dst_idx] * deg_inv.unsqueeze(1)

    mean_cur.index_add_(0, src_idx, weighted_cur)
    mean_ref.index_add_(0, src_idx, weighted_ref)

    lap_cur = v_current - mean_cur
    lap_ref = v_reference - mean_ref
    diff_sq = ((lap_cur - lap_ref) ** 2).sum(dim=1)
    if vertex_weights is not None:
        return (diff_sq * vertex_weights).sum() / vertex_weights.sum().clamp(min=1.0)
    return diff_sq.sum() / float(max(n_v, 1))
