"""Taramanın kareleri, oturtmanın kanonik çerçevesinde (Faz 2.8). Sahip: Eren.

Saç katmanının kenarı (hair.py) ve dokusu (hair_texture.py) aynı kareleri kullanır. COLMAP kamerası hizayla
(align.Alignment) kanonik çerçeveye taşınır; mercek bozulması kamerada değil ScanView.dist'te durur: maskeler ve ham
kareler bozulmalı, dokuya giren kare bozulması giderilmiş görüntüdür.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.pipeline.parallel import rowwise
from app.pipeline.texture.projection import Camera, Visibility

READ_THREADS = 8  # 4K kare ve maske okuma; OpenCV çözerken Python kilidini bırakır
MASK_PIXEL_M = 4e-4  # maskeler yüzeyde bu piksel boyuna küçültülür: saç çizgisi zaten bundan bulanık
MASK_MIN_COS = 0.3  # bundan eğik bakan karenin maskesi sayılmaz: kenardaki piksel yüzeyde santimetrelerce uzar
MASK_BLUR_M = 1e-3


@dataclass(frozen=True)
class ScanView:
    """Taramanın bir karesi."""

    cam: Camera  # kanonik çerçeve (metre), bozulmasız iğne deliği; cam.view = dosya adı
    dist: np.ndarray  # (4,) OPENCV: k1, k2, p1, p2

    @property
    def name(self) -> str:
        return self.cam.view

    def pixel_m(self, points: np.ndarray) -> float:
        """Karenin bir pikselinin noktaların uzaklığındaki boyu (metre)."""
        return float(np.median(np.linalg.norm(self.cam.center - points, axis=1)) / self.cam.K[0, 0])


def scan_views(cams: Iterable[Any], alignment: Any) -> list[ScanView]:
    """COLMAP kameraları (dense.ScanCamera) → kanonik çerçevede kareler."""
    out = []
    for c in cams:
        rot = c.R @ alignment.R.T
        center = alignment.apply((-c.R.T @ c.t)[None])[0]
        out.append(ScanView(Camera(c.name, c.K, rot, -rot @ center, c.width, c.height), np.asarray(c.dist)))
    return out


def facing(view: ScanView, points: np.ndarray, normals: np.ndarray, vis: Visibility, min_cos: float) -> np.ndarray:
    """(N,) kareye bakış kosinüsü; min_cos'tan eğik, kadraj dışı ve örtülü noktada 0."""
    cam = view.cam
    d = cam.center - points
    cos = np.einsum("ij,ij->i", d, normals) / np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    q = points @ cam.R.T + cam.t
    z = np.maximum(q[:, 2], 1e-9)
    u, v = cam.K[0, 0] * q[:, 0] / z + cam.K[0, 2], cam.K[1, 1] * q[:, 1] / z + cam.K[1, 2]
    pad = 0.01 * cam.width
    ok = (cos > min_cos) & (q[:, 2] > 0)
    ok &= (u > pad) & (u < cam.width - 1 - pad) & (v > pad) & (v < cam.height - 1 - pad)
    idx = np.flatnonzero(ok)
    if len(idx):
        seen = vis.visible(points[idx].astype(np.float32), normals[idx].astype(np.float32), cam.center)
        ok[idx[~seen]] = False
    return np.where(ok, cos, 0.0)


def raw_pixels(points: np.ndarray, view: ScanView) -> np.ndarray:
    """(N, 2) noktanın ham (bozulmalı) karedeki pikseli. Nokta kadrajda olmalı (facing)."""
    import cv2

    rvec = cv2.Rodrigues(view.cam.R)[0]
    pts = np.asarray(points, np.float64).reshape(-1, 1, 3)
    return cv2.projectPoints(pts, rvec, view.cam.t, view.cam.K, view.dist)[0].reshape(-1, 2)


def read_mask(path: Path, scale: float = 1.0) -> np.ndarray | None:
    """Maske dosyası, (H, W) float32 [0, 1]; scale < 1 alan ortalamasıyla küçültür. Dosya yoksa None."""
    import cv2

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if scale < 1.0:
        mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return mask.astype(np.float32) / 255.0


def sample_map(image: np.ndarray, px: np.ndarray) -> np.ndarray:
    """(M, 2) pikselden bilineer örnek: (H, W) için (M,), (H, W, C ≤ 4) için (M, C)."""
    import cv2

    def block(px: np.ndarray) -> np.ndarray:
        m, cols = len(px), 4096  # remap haritası her eksende < 32767 olmalı → (satır, 4096) biçimine katlanır
        grid = np.zeros((max(1, -(-m // cols)) * cols, 2), np.float32)
        grid[:m] = px
        map_x, map_y = (np.ascontiguousarray(grid[:, k].reshape(-1, cols)) for k in (0, 1))
        out = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out.reshape(len(grid), *image.shape[2:])[:m]

    return rowwise(block, px)


def in_threads(fn: Any, items: Sequence[Any]) -> list[Any]:
    with ThreadPoolExecutor(READ_THREADS) as pool:
        return list(pool.map(fn, items))


def hair_probability(
    work: Path, views: Sequence[ScanView], points: np.ndarray, normals: np.ndarray, vis: Visibility
) -> np.ndarray:
    """(N,) [0, 1] noktanın karelerin saç maskesindeki değeri: gören karelerin cos² ağırlıklı ortalaması. Hiçbir karenin
    MASK_MIN_COS'tan dik görmediği nokta NaN."""
    import cv2

    from app.pipeline.scan.masks import HAIR_MASK_DIR

    points, normals = np.asarray(points, np.float64), np.asarray(normals, np.float64)
    total, weight = np.zeros(len(points)), np.zeros(len(points))
    if not len(points):
        return total
    jobs = []
    for view in views:
        cos = facing(view, points, normals, vis, MASK_MIN_COS)
        idx = np.flatnonzero(cos)
        if len(idx):
            jobs.append((view, idx, cos[idx] ** 2))

    def sample(job: tuple[ScanView, np.ndarray, np.ndarray]) -> np.ndarray | None:
        view, idx, _ = job
        pixel = view.pixel_m(points[idx])
        scale = min(1.0, pixel / MASK_PIXEL_M)
        mask = read_mask(Path(work) / HAIR_MASK_DIR / f"{view.name}.png", scale)
        if mask is None:
            return None
        mask = cv2.GaussianBlur(mask, (0, 0), max(MASK_BLUR_M / pixel * scale, 0.5))
        return sample_map(mask, (raw_pixels(points[idx], view) + 0.5) * scale - 0.5)

    for (_, idx, w), value in zip(jobs, in_threads(sample, jobs), strict=True):
        if value is not None:
            total[idx] += w * value
            weight[idx] += w
    return np.where(weight > 0, total / np.maximum(weight, 1e-12), np.nan)
