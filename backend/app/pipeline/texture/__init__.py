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
from typing import Any

import numpy as np

from app.pipeline.export import vertex_normals
from app.pipeline.texture.blending import (
    ColorCorrection,
    apply_correction,
    color_correction,
    push_pull,
    sample,
    seed_flame_back_of_head,
    to_jpeg,
)
from app.pipeline.texture.projection import (
    FLAME_VERTEX_COUNT,
    Camera,
    Visibility,
    flame_ear_region,
    flame_front_lock,
    foreground_mask_weight,
    texel_surface,
    view_weights,
)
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
    masks: dict[str, Any] | None = None,
) -> BakeResult:
    """equalize: görünümler önden yana sırayla işlenir; her biri, önceki görünümlerle örtüşen texel'lerde
    birikmiş renge L*a*b* ile uydurulur (ön görünüm referanstır). None → ayar (BURUN_TEXTURE_EQUALIZE).
    masks: görünüm → Masks; kişi maskesi kenar sönümü ve saç örnekleri (kafa arkası dolgusu) için."""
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
    is_flame = len(vertices) == FLAME_VERTEX_COUNT
    has_front = any(cam.view == "front" for cam, _ in views)
    front_lock = flame_front_lock(points) if (is_flame and has_front) else None
    ear_mask = flame_ear_region(points) if is_flame else None
    lap("setup")

    coverage: dict[str, float] = {}
    per_view_w: list[np.ndarray] = []
    per_view_px: list[np.ndarray] = []
    hair_samples: list[np.ndarray] = []

    for cam, image in views:
        m_obj = masks.get(cam.view) if masks else None
        fg_w = None
        if m_obj is not None and hasattr(m_obj, "person"):
            # Kıyafet pikselleri boyun altına sızmasın; saç ve yüz/boyun derisi korunsun
            fg_bool = m_obj.person
            if getattr(m_obj, "hair", None) is not None and m_obj.hair.shape == image.shape[:2]:
                h_pts = image[m_obj.hair]
                if len(h_pts) >= 100:
                    hair_samples.append(h_pts[:: max(1, len(h_pts) // 2000)].astype(np.float32))
            fg_w = foreground_mask_weight(fg_bool)
        w, px = view_weights(points, texel_n, cam, vis, fg_weight=fg_w, front_lock=front_lock, ear_mask=ear_mask)
        per_view_w.append(w)
        per_view_px.append(px)
        coverage[cam.view] = round(float((w > 0).mean()), 3)
        lap(f"view_{cam.view}")

    # Kulak bölgesinde en dik gören tek görünüm baskın olsun (45° ile 90° üst üste binip çift kulak yapmasın)
    if ear_mask is not None and len(per_view_w) > 1:
        w_stack = np.stack(per_view_w, axis=0)  # (V, M)
        w_max = np.maximum(w_stack.max(axis=0, keepdims=True), 1e-8)
        dom = (w_stack / w_max) ** (4.0 * ear_mask[None, :])
        w_stack = w_stack * dom
        per_view_w = [w_stack[i] for i in range(len(views))]

    acc = np.zeros((len(points), 3), np.float32)
    wsum = np.zeros(len(points), np.float32)
    corrections: dict[str, ColorCorrection] = {}
    order = list(range(len(views)))
    if equalize:
        order.sort(key=lambda i: off_front_deg(views[i][0]))
    for i in order:
        cam, image = views[i]
        w, px = per_view_w[i], per_view_px[i]
        seen = w > 0
        if not seen.any():
            continue
        colors = sample(image, px[seen])
        if equalize and wsum.any():
            ws, prior = w[seen], wsum[seen]
            overlap = (ws > OVERLAP_MIN_WEIGHT) & (prior > OVERLAP_MIN_WEIGHT)
            reference = acc[seen][overlap] / prior[overlap, None]
            corrections[cam.view] = color_correction(reference, colors[overlap])
            colors = apply_correction(colors, corrections[cam.view])
        acc[seen] += colors * w[seen, None]
        wsum += w

    covered = wsum > 1e-6
    texel_color = np.zeros((len(points), 3), np.float32)
    texel_color[covered] = acc[covered] / wsum[covered, None]
    unseen = round(float(1 - covered.mean()), 3)

    if is_flame and masks is not None:
        texel_color, fill_covered = seed_flame_back_of_head(texel_color, covered, points, texel_n, hair_samples)
    else:
        fill_covered = covered

    flat = np.zeros((size * size, 3), np.float32)
    flat[raster.texel_index[fill_covered]] = texel_color[fill_covered]
    mask = np.zeros(size * size, bool)
    mask[raster.texel_index[fill_covered]] = True
    texture = push_pull(flat.reshape(size, size, 3), mask.reshape(size, size))
    lap("fill")
    jpeg = to_jpeg(texture)
    lap("encode")
    log.info("doku: %s px, kapsama %s, görülmeyen %.1f%%, süreler %s", size, coverage, unseen * 100, timings)
    if corrections:
        log.info(
            "renk eşitleme (L çarpanı, a, b): %s",
            {k: (c.l_gain, c.a_shift, c.b_shift) for k, c in corrections.items()},
        )
    return BakeResult(jpeg=jpeg, coverage=coverage, unseen=unseen, timings=timings, corrections=corrections)
