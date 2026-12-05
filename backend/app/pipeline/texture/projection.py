"""Texel'lerin fotoğraflara izdüşümü, görünürlük, kişi maskesi ve bölge kilidi. Sahip: Eren.

Kamera OpenCV kuralı (docs/api.md): X_kamera = R · X_dünya + t; x sağ, y aşağı, z ileri.
ağırlık = görünürlük × kişi_maskesi × bölge_kilidi × max(0, n·v)^k × kenar sönümü
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

NDOTV_POWER = 4  # yüzeye dik bakan görünüm baskın olsun
RAY_OFFSET_M = 2e-4  # kendi yüzeyine çarpmasın diye ışın başlangıcı normal yönünde 0,2 mm kaydırılır
EDGE_FADE_PX = 24  # görüntü kenarına yaklaşan izdüşümlerin ağırlığı sönümlenir
FLAME_VERTEX_COUNT = 5023


def _smooth_box(val: np.ndarray, lo: float, hi: float, fade: float) -> np.ndarray:
    rise = np.clip((val - (lo - fade)) / max(fade, 1e-6), 0.0, 1.0)
    fall = np.clip(((hi + fade) - val) / max(fade, 1e-6), 0.0, 1.0)
    return (rise * fall).astype(np.float32)


def flame_front_lock(points: np.ndarray) -> np.ndarray:
    """PLAN.md §3 ön görünüm kilidi: göz/kapak/kaş, burun delikleri ve dudaklarda [0, 1] yumuşak maske."""
    ax = np.abs(points[:, 0])
    y, z = points[:, 1], points[:, 2]
    eyes_brows = _smooth_box(ax, 0.009, 0.048, 0.008) * _smooth_box(y, 0.007, 0.045, 0.007) * np.clip((z - 0.012) / 0.010, 0.0, 1.0)
    lips = _smooth_box(ax, 0.0, 0.028, 0.008) * _smooth_box(y, -0.056, -0.030, 0.006) * np.clip((z - 0.032) / 0.010, 0.0, 1.0)
    nostrils = _smooth_box(ax, 0.0, 0.014, 0.005) * _smooth_box(y, -0.025, -0.013, 0.004) * np.clip((z - 0.048) / 0.008, 0.0, 1.0)
    return np.maximum.reduce([eyes_brows, lips, nostrils]).astype(np.float32)


def flame_ear_region(points: np.ndarray) -> np.ndarray:
    """FLAME kulak kepçesi ve kulak önü geçiş bölgesi [0, 1]: çoklu açı hayalet izini önlemek için."""
    ax = np.abs(points[:, 0])
    y, z = points[:, 1], points[:, 2]
    return (
        np.clip((ax - 0.056) / 0.008, 0.0, 1.0)
        * _smooth_box(y, -0.046, 0.040, 0.008)
        * np.clip((0.016 - z) / 0.012, 0.0, 1.0)
    ).astype(np.float32)


def foreground_mask_weight(person_mask: np.ndarray | None, erode_px: int = 5, feather_px: int = 12) -> np.ndarray | None:
    """Kişi maskesini kenardan aşındırıp yumuşatarak arka plan duvar sızıntısını sıfırlar."""
    if person_mask is None:
        return None
    m_u8 = person_mask.astype(np.uint8)
    if int(m_u8.sum()) < 500:  # sentetik/boş test görüntüsü: maskeleme yapma
        return None
    import cv2

    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m_u8 = cv2.erode(m_u8, k)
    if int(m_u8.sum()) < 200:
        return None
    dist = cv2.distanceTransform(m_u8, cv2.DIST_L2, 3)
    return np.clip(dist / max(float(feather_px), 1.0), 0.0, 1.0).astype(np.float32)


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
    points: np.ndarray,
    normals: np.ndarray,
    cam: Camera,
    vis: Visibility,
    fg_weight: np.ndarray | None = None,
    front_lock: np.ndarray | None = None,
    ear_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(M,) ağırlık ve (M, 2) piksel konumu. Arkası dönük, kadraj dışı ve arka plan texel'ler 0 alır."""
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
    if len(idx) == 0:
        return w, px
    fade = np.clip(margin[idx] / EDGE_FADE_PX, 0, 1)
    wt = (ndotv[idx] ** NDOTV_POWER) * fade

    if fg_weight is not None and fg_weight.shape == (cam.height, cam.width):
        xi = np.clip(np.round(px[idx, 0]).astype(np.int32), 0, cam.width - 1)
        yi = np.clip(np.round(px[idx, 1]).astype(np.int32), 0, cam.height - 1)
        wt = wt * fg_weight[yi, xi]

    if front_lock is not None:
        fl = front_lock[idx]
        if cam.view == "front":
            wt = wt * (1.0 + 5.0 * fl)
        else:
            wt = wt * (1.0 - 0.96 * fl)

    if ear_mask is not None and cam.view.startswith("video_"):
        # Kulak kıvrımlarında net fotoğraf görünümü video karesine baskın olsun
        wt = wt * (1.0 - 0.85 * ear_mask[idx])

    w[idx] = wt
    return w, px
