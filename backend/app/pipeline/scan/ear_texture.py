"""Kulağın dokusu, taramanın 4K karelerinden (Faz 2). Sahip: Eren.

Fotoğraf kameraları yüz noktalarına göre oturur; kulakta nokta yoktur ve izdüşüm orada kayar (Eren'in iki çekiminde
gerçek kameraya göre tipik 4–10 mm). Kulağın kıvrımları bu yüzden dokuda yanlış yere düşüyordu. Taramanın kameraları
kulakta da doğrudur ve kulağın biçimi zaten taramadandır (ears.py). Giriş noktası ear_patch; sonucu bake_texture'ın patch
argümanıdır, yalnız taramaya oturmuş kulakta çalışır:

1. Yer (zone): kepçe ve kökü; çevresindeki deride FADE_M boyunca fotoğrafların dokusuna karışır.
2. Kareler (hair_texture.choose_frames): kulak başına, yüzeyi dik ve net gören en çok MAX_FRAMES kare.
3. Harman, kare uzayında iki bantla: kaba renk (LOW_M) bütün karelerin yumuşak ortalaması, ince ayrıntı her texel'i en
   iyi gören karenin. UV'de bulanıklaştırma yoktur: atlasın parçaları birbirine karışmaz, dikişte basamak olmaz.
4. Ton (_photo_offsets): video ton eğrisi, sonra kulağın fotoğraflardaki kaba rengi. Fotoğrafta kulağın gerçek yeri,
   taramadan gelen dokunun kıvrımları fotoğrafta aranarak bulunur (_find_in_photo). Hiçbir fotoğrafta bulunamazsa
   oradaki derinin ortalama rengi (hair_texture.photo_colors).
5. Hiçbir karenin görmediği texel (kepçenin içi, kulak arkası oluğu) en yakın görülen texel'lerden dolar.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from app.pipeline.scan.ears import ROOT_M
from app.pipeline.scan.hair import HairMesh, _compact, _smooth_on_surface, _smoothstep
from app.pipeline.scan.hair_texture import (
    DOMINANCE_POWER,
    MASK_ERODE_M,
    MASK_FEATHER_M,
    TONE_BLUR_M,
    TONE_FIELD_M,
    choose_frames,
    frame_sharpness,
    photo_colors,
)
from app.pipeline.scan.views import ScanView, facing, in_threads, raw_pixels, sample_map
from app.pipeline.texture.projection import NDOTV_POWER, Camera, Visibility

log = logging.getLogger(__name__)

FADE_M = 0.010  # kulağın kökünden sonra fotoğraf dokusuna geçiş (şablonda)
MAX_FRAMES = 10
MIN_COS = 0.15
LOW_M = 1.5e-3  # iki bandın sınırı (Gauss σ, yüzeyde)
SEEN_WEIGHT = 1e-4  # bakış⁴ · maske: bunun altındaki texel görülmemiş sayılır
# Kulağı fotoğrafta arama: kıvrımların bandı (Gauss σ çifti), en büyük kayma, adım, en az ilinti. Eren'in iki çekiminde
# 12 görünüşte (ilinti 0,45–0,89) bulunan kayma, taramaya yerleştirilmiş gerçek kameranınkinden en çok 2 mm farklı.
FOLD_BAND_M = (1.2e-3, 4.8e-3)
FIND_REACH_M = 0.020
FIND_STEPS_M = (1e-3, 2.5e-4)
FIND_MIN_CORR = 0.4
FIND_SAMPLES = 4000
FIND_MIN_COS = 0.3

# (raster, texel noktaları, normalleri, video ton eğrisi) → (texel'ler (K,), renk (K, 3), pay (K,) [0, 1])
Patch = Callable[[Any, np.ndarray, np.ndarray, Any], tuple[np.ndarray, np.ndarray, np.ndarray]]


def ear_zone(faces: np.ndarray, fitted: Sequence[bool]) -> np.ndarray:
    """(V,) [0, 1]: oturmuş kulakların (sol, sağ) kepçesinde ve kökünde 1, FADE_M ötede 0."""
    from scipy.spatial import cKDTree

    from app.pipeline.fitting.eyelids import EYEBALL_FIRST_VERTEX
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.scan.hair import _pinna

    f = np.asarray(faces, np.int64)
    template = load_flame_data().v_template.astype(np.float64)
    pinna = _pinna(template, f[(f < EYEBALL_FIRST_VERTEX).all(axis=1)])
    zone = np.zeros(len(template))
    for sign, ok in zip((1.0, -1.0), fitted, strict=True):
        if ok:
            ear = template[pinna & (sign * template[:, 0] > 0)]
            zone = np.maximum(zone, 1.0 - _smoothstep((cKDTree(ear).query(template)[0] - ROOT_M) / FADE_M))
    zone[EYEBALL_FIRST_VERTEX:] = 0.0
    return zone


def ear_patch(
    hair: HairMesh,
    head_vertices: np.ndarray,
    head_faces: np.ndarray,
    views: Sequence[tuple[Camera, np.ndarray]] = (),
    masks: Mapping[str, Any] | None = None,
) -> Patch | None:
    """Taramaya oturmuş kulakların doku kaynağı; oturan kulak yoksa None. head_vertices: katmanın altındaki (kaymış)
    kafa. views, masks: işin fotoğrafları ve maskeleri (ton için); yoksa video tonu kalır."""
    fitted = list(hair.info.get("ear_from_scan") or [])
    if hair.scan is None or not any(fitted):
        return None
    v, f = np.asarray(head_vertices, np.float64), np.asarray(head_faces, np.int64)
    zone = ear_zone(f, fitted)

    def patch(raster: Any, points: np.ndarray, normals: np.ndarray, curve: Any) -> tuple[np.ndarray, ...]:
        t0 = time.perf_counter()
        cover = hair.opaque()  # saydam kenar kulağı örtmez
        vis = Visibility(np.concatenate([v, cover.vertices]), np.concatenate([f, cover.faces + len(v)]))
        parts, used = [], 0
        for sign in (1.0, -1.0):
            side = np.where(sign * v[:, 0] > 0, zone, 0.0)
            texels = np.flatnonzero((side[f] > 0).any(axis=1)[raster.tri_id])
            if not len(texels):
                continue
            corners, bary = f[raster.tri_id[texels]], raster.bary[texels]
            share = np.einsum("mk,mk->m", bary, side[corners])
            keep = share > 1e-3
            texels, corners, bary, share = texels[keep], corners[keep], bary[keep], share[keep]
            low, fine, folds, frames = _bake_ear(hair, v, f, side, vis, points[texels], normals[texels])
            color = _photo_tone(
                low, fine, folds, points[texels], normals[texels], corners, bary, v, f, side, vis, curve, views, masks
            )
            parts.append((texels, color, share))
            used += frames
        log.info("kulağın dokusu: %d kare, %.1f sn", used, time.perf_counter() - t0)
        return tuple(np.concatenate([part[k] for part in parts]) for k in range(3))

    return patch


def _bake_ear(
    hair: HairMesh,
    v: np.ndarray,
    f: np.ndarray,
    side: np.ndarray,
    vis: Visibility,
    points: np.ndarray,
    normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Bir kulağın texel'lerinin (points, normals) kaba rengi ve ince ayrıntısı (K, 3) float32 sRGB 0–255 (video tonu),
    kıvrım bandı (K,) ve kullanılan kare sayısı."""
    from app.pipeline.export import vertex_normals
    from app.pipeline.texture import _nearest_fill

    assert hair.scan is not None
    work, scan = hair.scan
    sub_v, sub_f, _ = _compact(v, f[(side[f] > 0).all(axis=1)])
    frames = choose_frames(
        sub_v, sub_f, vertex_normals(sub_v, sub_f).astype(np.float64), scan, vis, frame_sharpness(work)
    )[:MAX_FRAMES]
    if not frames:
        raise RuntimeError("kulağı gören tarama karesi yok")
    samples = in_threads(lambda view: _frame_samples(Path(work), view, points, normals, vis), frames)
    low, low_w = np.zeros((len(points), 3), np.float32), np.zeros(len(points), np.float32)
    best = np.zeros(len(points), np.float32)
    for at, w, coarse, _, _ in samples:
        low[at] += w[:, None] * coarse
        low_w[at] += w
        best[at] = np.maximum(best[at], w)
    fine, folds, fine_w = np.zeros_like(low), np.zeros_like(low_w), np.zeros_like(low_w)
    for at, w, _, detail, fold in samples:
        w = w * (w / np.maximum(best[at], 1e-12)) ** DOMINANCE_POWER
        fine[at] += w[:, None] * detail
        folds[at] += w * fold
        fine_w[at] += w
    seen = best > SEEN_WEIGHT
    low /= np.maximum(low_w, 1e-12)[:, None]
    fine *= (seen / np.maximum(fine_w, 1e-12))[:, None]
    folds = np.where(seen, folds / np.maximum(fine_w, 1e-12), np.nan)
    everywhere = np.ones(len(points), bool)
    _nearest_fill(low, seen, points, everywhere, everywhere)
    return low, fine, folds, len(frames)


def _frame_samples(
    work: Path, view: ScanView, points: np.ndarray, normals: np.ndarray, vis: Visibility
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Karenin gördüğü texel'ler: indeksler, ağırlık, kaba renk, ince ayrıntı ve kıvrım bandı. Kare kulağın çevresinden
    kırpılır."""
    import cv2

    from app.pipeline.texture.projection import foreground_mask_weight

    empty = np.zeros((0, 3), np.float32)
    cos = facing(view, points, normals, vis, MIN_COS)
    at = np.flatnonzero(cos)
    if not len(at):
        return at, empty[:, 0], empty, empty, empty[:, 0]
    px = raw_pixels(points[at], view)
    pixel = view.pixel_m(points[at])
    pad = int(np.ceil(3 * FOLD_BAND_M[1] / pixel))
    x0, y0 = np.maximum(np.floor(px.min(axis=0)).astype(int) - pad, 0)
    x1, y1 = np.ceil(px.max(axis=0)).astype(int) + pad + 1
    bgr = cv2.imread(str(work / "images" / view.name), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[:2] != (view.cam.height, view.cam.width):
        raise RuntimeError(f"tarama karesi okunamadı: {view.name}")
    image = np.ascontiguousarray(bgr[y0:y1, x0:x1, ::-1]).astype(np.float32)
    mask = cv2.imread(str(work / "masks" / f"{view.name}.png"), cv2.IMREAD_GRAYSCALE)
    weight = cos[at].astype(np.float32) ** NDOTV_POWER
    inside = np.ones(image.shape[:2], np.float32)
    if mask is not None:
        inside = (mask[y0:y1, x0:x1] > 127).astype(np.float32)
        erode, feather = (max(1, round(size / pixel)) for size in (MASK_ERODE_M, MASK_FEATHER_M))
        head = foreground_mask_weight(inside > 0, erode, feather)
        if head is not None:
            weight = weight * sample_map(head, px - (x0, y0))
    coarse = _inside_blur(image, inside, LOW_M / pixel)
    parts = (coarse, image - coarse, _fold_band(image, inside, pixel))
    return at, weight, *(sample_map(part, px - (x0, y0)) for part in parts)


def _inside_blur(image: np.ndarray, inside: np.ndarray, sigma: float) -> np.ndarray:
    """Maskeli (0/1) Gauss ortalaması: silüet kenarında arka plan karışmaz. image: (H, W, 3) ya da (H, W)."""
    import cv2

    density = np.maximum(cv2.GaussianBlur(inside, (0, 0), sigma), 1e-3)
    if image.ndim == 3:
        return cv2.GaussianBlur(image * inside[..., None], (0, 0), sigma) / density[..., None]
    return cv2.GaussianBlur(image * inside, (0, 0), sigma) / density


def _fold_band(image: np.ndarray, inside: np.ndarray, pixel: float) -> np.ndarray:
    """(H, W) kulak kıvrımlarının bandı: parlaklığın iki Gauss ortalamasının farkı. pixel: pikselin boyu (metre)."""
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    near, wide = (_inside_blur(gray, inside, max(size / pixel, 0.3)) for size in FOLD_BAND_M)
    return near - wide


def _find_in_photo(folds: np.ndarray, band: np.ndarray, px: np.ndarray, pixel: float) -> tuple[np.ndarray, float]:
    """Kıvrımların (M,) fotoğrafın kıvrım bandındaki (H, W) yeri: px'e eklenecek kayma (2,), piksel ve ilinti."""
    a = folds - folds.mean()
    shift, best = np.zeros(2), -1.0
    reach = FIND_REACH_M
    for step in FIND_STEPS_M:
        ticks = np.arange(-round(reach / step), round(reach / step) + 1) * step / pixel
        center = shift
        for dy in ticks:
            for dx in ticks:
                b = sample_map(band, px + center + (dx, dy))
                b = b - b.mean()
                corr = float(a @ b / max(np.sqrt((a @ a) * (b @ b)), 1e-9))
                if corr > best:
                    shift, best = center + (dx, dy), corr
        reach = step
    return shift, best


def _photo_offsets(
    lab: np.ndarray,
    folds: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    vis: Visibility,
    views: Sequence[tuple[Camera, np.ndarray]],
    masks: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Texel'lerin kaba renginin (lab) fotoğraflardakinden farkı (K, 3), ağırlığı (K,) ve fotoğraf başına kulağın
    bulunduğu ilinti. Video kareleri sayılmaz; kulağın bulunamadığı fotoğraf atlanır."""
    import cv2

    total, weight = np.zeros((len(points), 3)), np.zeros(len(points))
    found: dict[str, float] = {}
    for cam, image in views:
        mask = masks.get(cam.view)
        if mask is None or cam.view.startswith("video_"):
            continue
        cos = facing(ScanView(cam, np.zeros(4)), points, normals, vis, FIND_MIN_COS)
        at = np.flatnonzero((cos > 0) & np.isfinite(folds))
        if len(at) < FIND_SAMPLES // 4:
            continue
        q = (points[at] @ cam.R.T + cam.t) @ cam.K.T
        px = q[:, :2] / q[:, 2:]
        pixel = float(np.median(np.linalg.norm(cam.center - points[at], axis=1)) / cam.K[0, 0])
        pad = int(np.ceil((FIND_REACH_M + 3 * FOLD_BAND_M[1]) / pixel))
        x0, y0 = np.maximum(np.floor(px.min(axis=0)).astype(int) - pad, 0)
        x1, y1 = np.ceil(px.max(axis=0)).astype(int) + pad + 1
        part = np.ascontiguousarray(image[y0:y1, x0:x1]).astype(np.float32)
        inside = np.asarray(mask.person, np.float32)[y0:y1, x0:x1].copy()
        px = px - (x0, y0)
        few = np.linspace(0, len(at) - 1, min(FIND_SAMPLES, len(at))).astype(np.int64)
        shift, corr = _find_in_photo(folds[at[few]], _fold_band(part, inside, pixel), px[few], pixel)
        found[cam.view] = round(corr, 2)
        if corr < FIND_MIN_CORR:
            continue
        coarse = cv2.cvtColor(_inside_blur(part, inside, LOW_M / pixel) / 255.0, cv2.COLOR_RGB2Lab)
        w = cos[at] ** NDOTV_POWER * (sample_map(inside, px + shift) > 0.99)
        total[at] += w[:, None] * (sample_map(coarse, px + shift) - lab[at])
        weight[at] += w
    return total / np.maximum(weight, 1e-9)[:, None], weight, found


def _photo_tone(
    low: np.ndarray,
    fine: np.ndarray,
    folds: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    corners: np.ndarray,
    bary: np.ndarray,
    v: np.ndarray,
    f: np.ndarray,
    side: np.ndarray,
    vis: Visibility,
    curve: Any,
    views: Sequence[tuple[Camera, np.ndarray]],
    masks: Mapping[str, Any] | None,
) -> np.ndarray:
    """Texel rengi (K, 3) fotoğraf tonunda, float32 sRGB. corners, bary: texel'lerin üçgen köşeleri ve barisentrikleri."""
    import cv2

    from app.pipeline.export import vertex_normals
    from app.pipeline.texture.blending import apply_tone

    def toned(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, 0.0, 255.0)
        if curve is None or getattr(curve, "is_identity", True):
            return x
        return apply_tone(np.round(x).astype(np.uint8)[:, None], curve)[:, 0].astype(np.float32)

    def to_lab(x: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(x[:, None] / 255.0, cv2.COLOR_RGB2Lab)[:, 0]

    color = toned(low + fine)
    if not masks:
        return color
    try:
        sub_v, sub_f, ids = _compact(v, f[(side[f] > 0).any(axis=1)])
        row = np.zeros(len(v), np.int64)
        row[ids] = np.arange(len(ids))

        def to_vertices(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            total, count = np.zeros((len(ids), 3)), np.zeros(len(ids))
            for k in range(3):
                at, part = row[corners[:, k]], bary[:, k] * w
                count += np.bincount(at, part, len(ids))
                for c in range(3):
                    total[:, c] += np.bincount(at, part * x[:, c], len(ids))
            return total / np.maximum(count, 1e-9)[:, None], count

        coarse = to_lab(toned(low))
        diff, weight, found = _photo_offsets(coarse, folds, points, normals, vis, views, masks)
        log.info("kulağın fotoğraflardaki yeri (ilinti): %s", found)
        if weight.any():
            offset, trust = to_vertices(diff, weight)
            trust /= max(float(np.median(trust[trust > 0])), 1e-9)
        else:
            here, count = to_vertices(coarse, np.ones(len(coarse)))
            here = _smooth_on_surface(sub_v, sub_f, here, TONE_BLUR_M, count + 1e-9)
            n = vertex_normals(v, f)[ids].astype(np.float64)
            target, trust = photo_colors(sub_v, n, views, masks, vis, "skin")
            offset = target - here
            if not trust.any():
                return color
        offset = _smooth_on_surface(sub_v, sub_f, offset, TONE_FIELD_M, np.minimum(trust, 1.0) + 1e-5)
        lab = to_lab(color) + np.einsum("mk,mkc->mc", bary, offset[row[corners]]).astype(np.float32)
        lab[:, 0] = np.clip(lab[:, 0], 0.0, 100.0)
        return np.clip(cv2.cvtColor(lab[:, None], cv2.COLOR_Lab2RGB)[:, 0] * 255.0, 0.0, 255.0)
    except Exception:
        log.exception("kulağın rengi fotoğraflara uydurulamadı; video tonu kalıyor")
        return color
