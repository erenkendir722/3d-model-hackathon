"""Modeli bir kameradan çizer: ışın izleme (open3d RaycastingScene, CPU), belirlenimci. Sahip: Eren.

Piksel (x, y) tam sayı koordinatı piksel merkezidir (OpenCV; texture/profile_align.py ile aynı). Renk ışıksızdır:
doku fotoğraflardan piştiği için ışığı zaten taşır, fotoğrafla doğrudan karşılaştırılır.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.eval.glb import GlbMesh
from app.pipeline.texture.projection import Camera


@dataclass
class Render:
    hit: np.ndarray  # (H, W) bool: mesh'in vurduğu pikseller
    face: np.ndarray  # (H, W) int64, boşta -1 (GLB yüz indeksi = FLAME yüz indeksi)
    bary: np.ndarray  # (H, W, 3) float32: vurulan üçgende barycentric ağırlıklar
    depth: np.ndarray  # (H, W) float64: kamera z'si (m), boşta inf
    rgb: np.ndarray | None  # (H, W, 3) float32, 0–1 sRGB; boşta 0. Doku yoksa None


class Renderer:
    """Mesh başına bir kez kurulur; her kamera için render() çağrılır."""

    def __init__(self, mesh: GlbMesh) -> None:
        import open3d as o3d

        self.mesh = mesh
        self._o3d = o3d
        self._scene = o3d.t.geometry.RaycastingScene()
        self._scene.add_triangles(
            o3d.core.Tensor(mesh.vertices.astype(np.float32)), o3d.core.Tensor(mesh.faces.astype(np.uint32))
        )

    def render(self, cam: Camera, color: bool = True) -> Render:
        h, w = int(cam.height), int(cam.width)
        ys, xs = np.mgrid[0:h, 0:w]
        pix = np.stack([xs.ravel(), ys.ravel(), np.ones(h * w)], axis=1).astype(np.float64)
        dirs = (pix @ np.linalg.inv(cam.K).T) @ cam.R  # kamera ışını → dünya: Rᵀ·d
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        rays = np.hstack([np.broadcast_to(cam.center, dirs.shape), dirs]).astype(np.float32)
        ans = self._scene.cast_rays(self._o3d.core.Tensor(rays))
        prim = ans["primitive_ids"].numpy()
        hit = prim != self._scene.INVALID_ID
        face = np.where(hit, prim.astype(np.int64), -1)
        uv = ans["primitive_uvs"].numpy().astype(np.float32)
        bary = np.zeros((h * w, 3), np.float32)
        bary[hit] = np.stack([1.0 - uv[hit, 0] - uv[hit, 1], uv[hit, 0], uv[hit, 1]], axis=1)
        depth = np.full(h * w, np.inf)
        depth[hit] = ans["t_hit"].numpy()[hit].astype(np.float64) * (dirs[hit] @ cam.R[2])

        rgb = None
        if color and self.mesh.texture is not None:
            rgb = np.zeros((h * w, 3), np.float32)
            corners = self.mesh.faces[face[hit]]  # (M, 3)
            uvs = np.einsum("mk,mkd->md", bary[hit], self.mesh.uvs[corners])
            rgb[hit] = sample_texture(self.mesh.texture, uvs)
            rgb = rgb.reshape(h, w, 3)
        return Render(hit.reshape(h, w), face.reshape(h, w), bary.reshape(h, w, 3), depth.reshape(h, w), rgb)


def sample_texture(texture: np.ndarray, uvs: np.ndarray) -> np.ndarray:
    """glTF UV'lerinde çift doğrusal örnekleme (kenarda kenetli). Çıktı 0–1 sRGB, float32."""
    th, tw = texture.shape[:2]
    x = np.clip(uvs[:, 0] * tw - 0.5, 0.0, tw - 1.0)
    y = np.clip(uvs[:, 1] * th - 0.5, 0.0, th - 1.0)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, tw - 1), np.minimum(y0 + 1, th - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    tex = texture.astype(np.float32) / 255.0
    top = tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx
    bottom = tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)
