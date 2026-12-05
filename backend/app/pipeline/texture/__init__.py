"""Doku: fotoğrafların UV atlasına izdüşümü ve harmanlanması (F4). Sahip: Eren.

    uv_raster.py   UV atlası (xatlas ya da FLAME UV) + texel → üçgen + barycentric (bir kerelik)
    projection.py  texel 3D noktası/normali → her görünüme izdüşüm; görünürlük (Open3D RaycastingScene);
                   ağırlık = görünürlük × max(0, n·v)^k × kenar sönümü
    blending.py    v1 ağırlıklı ortalama, push-pull dolgu (padding dahil); TODO v2 renk eşitleme + çok bant

bake_texture(...) mesh'ten bağımsızdır: yer tutucu kafada da oturtulmuş FLAME'de de aynı çalışır.
"""

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from app.pipeline.export import vertex_normals
from app.pipeline.texture.blending import push_pull, sample, to_jpeg
from app.pipeline.texture.projection import Camera, Visibility, texel_surface, view_weights
from app.pipeline.texture.uv_raster import UVAtlas

log = logging.getLogger(__name__)


@dataclass
class BakeResult:
    jpeg: bytes
    coverage: dict[str, float]  # görünüm → ağırlık aldığı texel oranı
    unseen: float  # hiçbir görünümden görülmeyip dolguyla doldurulan texel oranı
    timings: dict[str, float] = field(default_factory=dict)


def bake_texture(
    vertices: np.ndarray,
    faces: np.ndarray,
    atlas: UVAtlas,
    views: list[tuple[Camera, np.ndarray]],
    size: int,
) -> BakeResult:
    t0 = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(name: str) -> None:
        nonlocal t0
        now = time.perf_counter()
        timings[name] = round(now - t0, 3)
        t0 = now

    raster = atlas.raster(size)
    normals = vertex_normals(vertices, faces)
    points, texel_n = texel_surface(vertices, faces, normals, raster.tri_id, raster.bary)
    vis = Visibility(vertices, faces)
    lap("setup")

    acc = np.zeros((len(points), 3), np.float32)
    wsum = np.zeros(len(points), np.float32)
    coverage: dict[str, float] = {}
    for cam, image in views:
        w, px = view_weights(points, texel_n, cam, vis)
        seen = w > 0
        acc[seen] += sample(image, px[seen]) * w[seen, None]
        wsum += w
        coverage[cam.view] = round(float(seen.mean()), 3)
        lap(f"view_{cam.view}")

    covered = wsum > 1e-6
    flat = np.zeros((size * size, 3), np.float32)
    flat[raster.texel_index[covered]] = acc[covered] / wsum[covered, None]
    mask = np.zeros(size * size, bool)
    mask[raster.texel_index[covered]] = True
    texture = push_pull(flat.reshape(size, size, 3), mask.reshape(size, size))
    lap("fill")
    jpeg = to_jpeg(texture)
    lap("encode")
    unseen = round(float(1 - covered.mean()), 3)
    log.info("doku: %s px, kapsama %s, görülmeyen %.1f%%, süreler %s", size, coverage, unseen * 100, timings)
    return BakeResult(jpeg=jpeg, coverage=coverage, unseen=unseen, timings=timings)
