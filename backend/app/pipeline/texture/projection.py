"""Texel'lerin fotoğraflara izdüşümü, görünürlük ve ağırlık. Sahip: Eren.

Kamera OpenCV kuralı (docs/api.md): X_kamera = R · X_dünya + t; x sağ, y aşağı, z ileri.
ağırlık = görünürlük × max(0, n·v)^k × kenar sönümü   (kişi maskesi: v2, segmentation.py ile)
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

NDOTV_POWER = 4  # yüzeye dik bakan görünüm baskın olsun
RAY_OFFSET_M = 2e-4  # kendi yüzeyine çarpmasın diye ışın başlangıcı normal yönünde 0,2 mm kaydırılır
EDGE_FADE_PX = 24  # görüntü kenarına yaklaşan izdüşümlerin ağırlığı sönümlenir


@dataclass
class Camera:
    view: str
    K: np.ndarray  # (3, 3)
    R: np.ndarray  # (3, 3)
    t: np.ndarray  # (3,)
    width: int
    height: int

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Camera":
        return cls(
            view=d["view"],
            K=np.asarray(d["K"], np.float64),
            R=np.asarray(d["R"], np.float64),
            t=np.asarray(d["t"], np.float64).reshape(3),
            width=int(d["width"]),
            height=int(d["height"]),
        )

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t


def texel_surface(
    vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, tri_id: np.ndarray, bary: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Texel'lerin 3D noktası ve (yumuşak) normali."""
    corners = faces[tri_id]  # (M, 3)
    points = np.einsum("mk,mkd->md", bary, vertices[corners])
    n = np.einsum("mk,mkd->md", bary, normals[corners])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return points.astype(np.float32), n.astype(np.float32)


def project(points: np.ndarray, cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    cam_pts = points.astype(np.float64) @ cam.R.T + cam.t
    z = cam_pts[:, 2]
    uvw = cam_pts @ cam.K.T
    px = uvw[:, :2] / np.where(np.abs(uvw[:, 2:3]) < 1e-9, 1e-9, uvw[:, 2:3])
    return px.astype(np.float32), z


class Visibility:
    """Open3D RaycastingScene (CPU, Embree). Mesh başına bir kez kurulur, her görünümde kullanılır."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        import open3d as o3d

        self._o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(
            o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32))
        )

    def visible(self, points: np.ndarray, normals: np.ndarray, cam_center: np.ndarray) -> np.ndarray:
        to_cam = cam_center[None, :].astype(np.float32) - points
        dist = np.linalg.norm(to_cam, axis=1)
        dirs = to_cam / np.maximum(dist[:, None], 1e-9)
        origins = points + normals * RAY_OFFSET_M
        rays = self._o3d.core.Tensor(np.hstack([origins, dirs]).astype(np.float32))
        t_hit = self.scene.cast_rays(rays)["t_hit"].numpy()
        return t_hit >= dist - RAY_OFFSET_M


def view_weights(
    points: np.ndarray, normals: np.ndarray, cam: Camera, vis: Visibility
) -> tuple[np.ndarray, np.ndarray]:
    """(M,) ağırlık ve (M, 2) piksel konumu. Arkası dönük ve kadraj dışı texel'ler 0 alır."""
    px, z = project(points, cam)
    view_dir = cam.center[None, :] - points
    view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-12)
    ndotv = np.einsum("ij,ij->i", normals, view_dir)

    w = np.zeros(len(points), np.float32)
    margin = np.minimum.reduce([px[:, 0], px[:, 1], cam.width - 1 - px[:, 0], cam.height - 1 - px[:, 1]])
    candidate = (ndotv > 0.05) & (z > 0) & (margin > 0)
    if not candidate.any():
        return w, px
    idx = np.flatnonzero(candidate)
    seen = vis.visible(points[idx], normals[idx], cam.center)
    idx = idx[seen]
    fade = np.clip(margin[idx] / EDGE_FADE_PX, 0, 1)
    w[idx] = (ndotv[idx] ** NDOTV_POWER) * fade
    return w, px
