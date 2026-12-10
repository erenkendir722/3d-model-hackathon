"""Görünüm ağırlığının torch/CUDA sürümü. Sahip: Eren.

`projection.view_weights` ile aynı hesap ve aynı sonuç (yuvarlama farkı içinde): izdüşüm ve bakış açısı float64,
piksel konumu ve kenar sönümü float32. Görünürlük yine Open3D Embree ile CPU'da sınanır; ışınlar GPU'da kurulur,
yalnız aday texel'ler (kameraya dönük ve kadrajda) için CPU'ya iner.

Neden: 4096² atlasta ~10 milyon texel var. 12 görünümde (5 fotoğraf + 7 video karesi) izdüşüm, normalleştirme ve
kenar sönümü numpy'da görünüm başına ~1,2 sn sürüyordu (toplam ~14 sn, 10 Aralık); ışın izlemenin kendisi 0,3 sn.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from app.pipeline.texture.projection import EDGE_FADE_PX, NDOTV_POWER, RAY_OFFSET_M, Camera, Visibility

if TYPE_CHECKING:
    import torch


def _norm3(x: torch.Tensor) -> torch.Tensor:
    """(N, 3) satır uzunluğu, numpy'daki sırayla: sqrt(x0² + x1² + x2²)."""
    import torch

    return torch.sqrt(x[:, 0] * x[:, 0] + x[:, 1] * x[:, 1] + x[:, 2] * x[:, 2])


def _affine(
    x: torch.Tensor | list[torch.Tensor], a: np.ndarray, b: np.ndarray | None = None
) -> list[torch.Tensor]:
    """y_i = Σ_j a_ij x_j (+ b_i); x (N, 3) ya da üç sütun. Döner: üç sütun (float64)."""
    cols = [x[:, j] for j in range(3)] if not isinstance(x, list) else x
    out = []
    for i in range(3):
        y = cols[0] * float(a[i, 0]) + cols[1] * float(a[i, 1]) + cols[2] * float(a[i, 2])
        out.append(y if b is None else y + float(b[i]))
    return out


class DeviceTexels:
    """Texel noktası, normali ve bölge maskeleri GPU'da. bake_texture'da bir kez kurulur, her görünümde kullanılır."""

    def __init__(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        front_lock: np.ndarray | None,
        ear_mask: np.ndarray | None,
        device: Any,
    ) -> None:
        import torch

        def put(a: np.ndarray | None) -> torch.Tensor | None:
            return None if a is None else torch.as_tensor(np.ascontiguousarray(a, np.float32), device=device)

        self.device = device
        self.count = len(points)
        self.points = put(points)
        self.normals = put(normals)
        self.front_lock = put(front_lock)
        self.ear_mask = put(ear_mask)


def view_weights_torch(
    texels: DeviceTexels, cam: Camera, vis: Visibility, fg_weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """projection.view_weights'in GPU gövdesi: (M,) ağırlık ve (M, 2) piksel konumu (numpy, float32)."""
    import torch

    dev = texels.device
    with torch.no_grad():
        # İzdüşüm float64, eleman eleman: (M, 3) @ (3, 3) float64 matmul 3090'da ~50 ms, bu ~5 ms
        p64 = texels.points.double()
        cam_pts = _affine(p64, cam.R, cam.t)
        z = cam_pts[2]
        u, v, den = _affine(cam_pts, cam.K)
        del cam_pts
        den = torch.where(den.abs() < 1e-9, torch.full_like(den, 1e-9), den)
        px = torch.stack([u / den, v / den], dim=1).float()
        del u, v, den

        center = torch.as_tensor(np.asarray(cam.center, np.float64), device=dev)
        view_dir = center[None, :] - p64
        del p64
        view_dir /= torch.clamp(_norm3(view_dir), min=1e-12)[:, None]
        n64 = texels.normals.double()
        ndotv = n64[:, 0] * view_dir[:, 0] + n64[:, 1] * view_dir[:, 1] + n64[:, 2] * view_dir[:, 2]
        del view_dir, n64

        w = torch.zeros(texels.count, dtype=torch.float32, device=dev)
        margin = torch.minimum(
            torch.minimum(px[:, 0], px[:, 1]),
            torch.minimum((cam.width - 1) - px[:, 0], (cam.height - 1) - px[:, 1]),
        )
        candidate = (ndotv > 0.05) & (z > 0) & (margin > 0)
        idx = torch.nonzero(candidate).squeeze(1)
        del candidate, z
        if len(idx) == 0:
            return w.cpu().numpy(), px.cpu().numpy()

        # Görünürlük: projection.Visibility.visible ile aynı ışınlar (float32), isabet Embree'de
        pts, nrm = texels.points[idx], texels.normals[idx]
        to_cam = torch.as_tensor(cam.center.astype(np.float32), device=dev)[None, :] - pts
        dist = _norm3(to_cam)
        dirs = to_cam / torch.clamp(dist, min=1e-9)[:, None]
        rays = torch.cat([pts + nrm * RAY_OFFSET_M, dirs], dim=1)
        del pts, nrm, to_cam, dirs
        t_hit = torch.as_tensor(vis.cast(rays.cpu().numpy()), device=dev)
        del rays
        idx = idx[t_hit >= dist - RAY_OFFSET_M]
        del t_hit, dist
        if len(idx) == 0:
            return w.cpu().numpy(), px.cpu().numpy()

        fade = torch.clamp(margin[idx] / EDGE_FADE_PX, 0, 1)
        wt = (ndotv[idx] ** NDOTV_POWER) * fade
        del margin, ndotv, fade

        if fg_weight is not None and fg_weight.shape == (cam.height, cam.width):
            fg = torch.as_tensor(np.ascontiguousarray(fg_weight, np.float32), device=dev)
            xi = torch.clamp(torch.round(px[idx, 0]).to(torch.int64), 0, cam.width - 1)
            yi = torch.clamp(torch.round(px[idx, 1]).to(torch.int64), 0, cam.height - 1)
            wt = wt * fg[yi, xi]
            del fg, xi, yi

        if texels.front_lock is not None:
            fl = texels.front_lock[idx]
            wt = wt * (1.0 + 5.0 * fl) if cam.view == "front" else wt * (1.0 - 0.96 * fl)

        if texels.ear_mask is not None and cam.view.startswith("video_"):
            wt = wt * (1.0 - 0.85 * texels.ear_mask[idx])

        w[idx] = wt.float()
        return w.cpu().numpy(), px.cpu().numpy()
