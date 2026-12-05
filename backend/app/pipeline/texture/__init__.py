"""Doku: fotoğrafların UV atlasına izdüşümü ve harmanlanması (F4). Sahip: Eren.

    uv_raster.py   UV atlası (xatlas ya da FLAME UV) + texel → üçgen + barycentric (bir kerelik)
    projection.py  texel 3D noktası/normali → her görünüme izdüşüm; görünürlük (Open3D RaycastingScene);
                   ağırlık = görünürlük × max(0, n·v)^k × kenar sönümü
    blending.py    v1 ağırlıklı ortalama, push-pull dolgu (padding dahil); v2 renk eşitleme (L*a*b*);
                   TODO v2 çok bant

bake_texture(...) mesh'ten bağımsızdır: yer tutucu kafada da oturtulmuş FLAME'de de aynı çalışır.
"""

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from app.pipeline.export import vertex_normals
from app.pipeline.texture.blending import (
    ColorCorrection,
    apply_correction,
    color_correction,
    push_pull,
    sample,
    to_jpeg,
)
from app.pipeline.texture.projection import Camera, Visibility, texel_surface, view_weights
from app.pipeline.texture.uv_raster import UVAtlas

log = logging.getLogger(__name__)


@dataclass
class BakeResult:
    jpeg: bytes
    coverage: dict[str, float]  # görünüm → ağırlık aldığı texel oranı
    unseen: float  # hiçbir görünümden görülmeyip dolguyla doldurulan texel oranı
    timings: dict[str, float] = field(default_factory=dict)
    corrections: dict[str, ColorCorrection] = field(default_factory=dict)  # yalnız eşitleme açıksa


# Eşitlemede örtüşme sayılması için iki tarafın da en az bu ağırlıkla görmesi gerekir (kenar/eğik texel'ler dışarıda).
OVERLAP_MIN_WEIGHT = 0.2


def off_front_deg(cam: Camera) -> float:
    """Kameranın bakış yönü ile ön görünüm (−Z'ye bakış) arasındaki açı. Ön = 0°, profil ≈ 90°."""
    forward = np.asarray(cam.R, np.float64)[2]  # kamera +z ekseni dünya çerçevesinde
    return float(np.degrees(np.arccos(np.clip(-forward[2] / max(np.linalg.norm(forward), 1e-12), -1.0, 1.0))))


def bake_texture(
    vertices: np.ndarray,
    faces: np.ndarray,
    atlas: UVAtlas,
    views: list[tuple[Camera, np.ndarray]],
    size: int,
    equalize: bool | None = None,
) -> BakeResult:
    """equalize: görünümler önden yana sırayla işlenir; her biri, önceki görünümlerle örtüşen texel'lerde
    birikmiş renge L*a*b* ile uydurulur (ön görünüm referanstır). None → ayar (BURUN_TEXTURE_EQUALIZE)."""
    if equalize is None:
        from app.config import get_settings

        equalize = get_settings().texture_equalize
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
    corrections: dict[str, ColorCorrection] = {}
    ordered = sorted(views, key=lambda v: off_front_deg(v[0])) if equalize else views
    for cam, image in ordered:
        w, px = view_weights(points, texel_n, cam, vis)
        seen = w > 0
        colors = sample(image, px[seen])
        if equalize and wsum.any():
            ws, prior = w[seen], wsum[seen]
            overlap = (ws > OVERLAP_MIN_WEIGHT) & (prior > OVERLAP_MIN_WEIGHT)
            reference = acc[seen][overlap] / prior[overlap, None]
            corrections[cam.view] = color_correction(reference, colors[overlap])
            colors = apply_correction(colors, corrections[cam.view])
        acc[seen] += colors * w[seen, None]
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
    if corrections:
        log.info(
            "renk eşitleme (L çarpanı, a, b): %s",
            {k: (c.l_gain, c.a_shift, c.b_shift) for k, c in corrections.items()},
        )
    return BakeResult(jpeg=jpeg, coverage=coverage, unseen=unseen, timings=timings, corrections=corrections)
