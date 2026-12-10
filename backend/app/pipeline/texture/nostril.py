"""Burun deliği açıklığı: FLAME cebinin ne kadarının delik sayılacağı o kişinin fotoğraflarından seçilir. Sahip: Eren.

Neden (10 Aralık, 1.6): FLAME'in burun deliği sığ bir çukurdur. Delik eskiden sabit bir ortam örtmesi eşiğinden
başlıyordu (projection.NOSTRIL_AO_RANGE: ağırlık 0,5 AO 0,55'te). Set A'nın yüze hizalı 10 giriş görünümünün
hepsinde fotoğraftaki koyu delik çukurun daha sığ bir eş-örtme çizgisine oturdu (görünüm başına en iyi eşik
0,23–0,30). Çukurun girişi gerçekte deliğin parçası. Model orayı cilt saydığı için fotoğrafın koyuluğu girişe
boyanıyor, alttan bakışta siyah cebin yanında kahverengi bir hilal kalıyordu: fotoğraftaki deliğin %79–82'si
modelin deliği dışındaydı. Seçilen eşikte (iki yanda 0,25) %21–33; toplanan IoU sağda 0,19 → 0,60, solda
0,15 → 0,48.

Eşik her işte o kişinin giriş görünümlerinden, yan başına seçilir. Sabit bir sayı tek kişinin burnuna ayarlanmış
olurdu; değerlendirme fotoğrafları (Set B) bu adıma hiç girmez.
- Görünüm başına: varsayılan cebin görünen kısmının NOSTRIL_SEARCH_MM çevresinde fotoğrafın L*'ı Otsu ile delik ve
  deri diye ayrılır. Kolumellanın iki yanında en büyük koyu leke o yanın deliğidir.
- Model deliği: cebin derin kısmından (eski eşiğin cebi) örtmesi τ'nun üstünde kalarak ulaşılan yüzey (_basin);
  çizimde piksel başına (barycentric). Bağlantı şartı olmadan kanat oluğu gibi başka içbükey yerler de
  (örtme 0,2–0,4) düşük eşikte delik sayılıp siyaha boyanıyordu.
- Bütün görünümlerde toplanan kesişim / birleşim (mm²) en yüksek olan τ seçilir.
- Delik rengi fotoğraftaki lekelerin medyanıdır (önce fotoğraflar, yoksa video kareleri). Set A'da ön ve
  45° fotoğrafta lekenin medyanı L* 2–4: delik içi fotoğrafta neredeyse siyah.
Kanıt yetersizse (iki yanda da NOSTRIL_MIN_VIEWS'ten az görünüm) None döner; doku eski kurala döner.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from app.pipeline.texture.projection import NOSTRIL_AO_RANGE, project

if TYPE_CHECKING:
    from app.pipeline.texture.projection import Camera, Visibility

log = logging.getLogger(__name__)

# Eski kural: ağırlık NOSTRIL_AO_RANGE'de 0 → 1 (0,5 aralığın ortasında)
NOSTRIL_DEFAULT_TAU = 0.5 * (NOSTRIL_AO_RANGE[0] + NOSTRIL_AO_RANGE[1])
# Seçilen eşikte cep ağırlığı τ ± bu aralıkta 0 → 1. Çukurun girişinde örtme yavaş değişir; eski aralığın yarı
# genişliği (0,1) burada deliğin çevresinde mm'lerce geniş yarı koyu bir hale bırakıyordu.
NOSTRIL_TAU_HALF = 0.05
# Delik, FLAME cebinin derin kısmından (eski eşiğin cebi) en çok bu kadar taşar. Örtme tek başına ayıramıyor: Set A'da
# kanat oluğu cebe 0,26 düzeyinde bağlıydı (girişle aynı), ama derin cepten 6,6–11,6 mm uzakta; giriş halkası ≤ 5,8 mm.
NOSTRIL_REACH_M = 0.006
NOSTRIL_TAU_GRID = tuple(float(t) for t in np.round(np.arange(0.15, 0.6501, 0.025), 3))
# Fotoğrafta delik araması: varsayılan cebin görünen kısmı + bu kadar (eval/likeness.py'deki ölçümle aynı pay)
NOSTRIL_SEARCH_MM = 3.0
NOSTRIL_BLOB_MM2 = (2.0, 150.0)  # bu aralık dışındaki koyu leke delik sayılmaz
NOSTRIL_MIN_CONTRAST = 10.0  # leke ile çevresindeki deri arasında en az bu kadar L* (yoksa delik seçilemiyor)
NOSTRIL_MIN_VIEWS = 3  # bir yanın eşiği için en az bu kadar görünümde leke
NOSTRIL_ROI_PAD_PX = 40


@dataclass
class NostrilOpening:
    split_x: float  # yanlar bu x'te ayrılır (m): x < split_x kişinin sağı
    tau: tuple[float, float]  # (sağ, sol) örtme eşiği: cep ağırlığı burada 0,5
    basin: np.ndarray  # (V,) cebe bağlanma düzeyi (_basin)
    hole_rgb: np.ndarray | None  # (3,) 0–255, fotoğraftaki deliğin rengi
    views: tuple[int, int]  # (sağ, sol) kanıt veren görünüm sayısı
    iou: tuple[float, float]  # seçilen eşikte toplanmış IoU
    iou_default: tuple[float, float]  # eski eşikte

    def weight(self, x: np.ndarray) -> np.ndarray:
        """(V,) cep ağırlığı [0, 1]: bağlanma düzeyi τ − NOSTRIL_TAU_HALF → τ + NOSTRIL_TAU_HALF arasında 0 → 1."""
        tau = np.where(x < self.split_x, self.tau[0], self.tau[1])
        lo = tau - NOSTRIL_TAU_HALF
        return np.clip((self.basin - lo) / (2.0 * NOSTRIL_TAU_HALF), 0.0, 1.0).astype(np.float32)


def default_weight(ao: np.ndarray) -> np.ndarray:
    lo, hi = NOSTRIL_AO_RANGE
    return np.clip((ao - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _split_x(x: np.ndarray) -> float | None:
    """İki cebi ayıran x: sıralı x'lerde en büyük boşluğun ortası. Boşluk 2 mm'den küçükse None."""
    xs = np.sort(x)
    if len(xs) < 4:
        return None
    gaps = np.diff(xs)
    i = int(np.argmax(gaps))
    if gaps[i] < 0.002 or i < 1 or i > len(xs) - 3:
        return None
    return float(0.5 * (xs[i] + xs[i + 1]))


def _basin(vertices: np.ndarray, faces: np.ndarray, ao: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """(V,) vertex'in cebe bağlanma düzeyi: tohumlardan (cebin derin kısmı) o vertex'e giden kenar yollarında en
    düşük örtmenin en büyüğü (en geniş yol). Cebin çukurunda örtme tohuma doğru artar, düzey örtmenin kendisidir;
    ayrı bir çukurda aradaki dışbükey sırtın örtmesidir. Örtmesi hesaplanmamış ya da tohumlardan NOSTRIL_REACH_M'den
    uzak vertex'ler 0."""
    import heapq

    from scipy.spatial import cKDTree

    n_v = len(ao)
    cand = ao > 0
    if len(seeds):
        reach, _ = cKDTree(vertices[seeds]).query(vertices, distance_upper_bound=NOSTRIL_REACH_M)
        cand &= np.isfinite(reach)
    f = faces[cand[faces].all(axis=1)]
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    b = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    start = np.searchsorted(a, np.arange(n_v + 1))
    level = np.zeros(n_v, np.float64)
    heap: list[tuple[float, int]] = []
    for s in seeds:
        level[s] = ao[s]
        heap.append((-float(ao[s]), int(s)))
    heapq.heapify(heap)
    while heap:
        neg, u = heapq.heappop(heap)
        if -neg < level[u]:
            continue
        for v in b[start[u] : start[u + 1]]:
            lv = min(-neg, float(ao[v]))
            if lv > level[v]:
                level[v] = lv
                heapq.heappush(heap, (-lv, int(v)))
    return level.astype(np.float32)


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=128)
    p = hist.astype(np.float64) / max(int(hist.sum()), 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0, m0 = np.cumsum(p), np.cumsum(p * centers)
    between = (m0[-1] * w0 - m0) ** 2 / np.maximum(w0 * (1.0 - w0), 1e-12)
    return float(centers[int(np.argmax(between))])


@dataclass
class _SideEvidence:
    photo: float  # mm²: fotoğraf lekesi
    inter: np.ndarray  # (T,) mm²: fotoğraf lekesi ∩ model deliği (τ)
    union: np.ndarray  # (T,)
    inter_default: float
    union_default: float
    colors: np.ndarray  # (K, 3) lekenin fotoğraf pikselleri


def _view_evidence(
    cam: Camera,
    image: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    basin: np.ndarray,
    cand: np.ndarray,
    pocket_face: np.ndarray,
    split_x: float,
    vis: Visibility,
) -> dict[int, _SideEvidence]:
    """Bir görünümün iki yanı için kanıt (0: sağ, 1: sol). Delik seçilemeyen yan dönmez. cand: örtmesi hesaplanan
    (burun altı) vertex'ler; arama penceresi bunların izdüşümüdür."""
    import cv2

    px, z = project(vertices[cand], cam)
    if len(cand) == 0 or (z <= 0).any():
        return {}
    x0 = max(int(np.floor(px[:, 0].min())) - NOSTRIL_ROI_PAD_PX, 0)
    y0 = max(int(np.floor(px[:, 1].min())) - NOSTRIL_ROI_PAD_PX, 0)
    x1 = min(int(np.ceil(px[:, 0].max())) + NOSTRIL_ROI_PAD_PX, cam.width - 1)
    y1 = min(int(np.ceil(px[:, 1].max())) + NOSTRIL_ROI_PAD_PX, cam.height - 1)
    if x1 - x0 < 8 or y1 - y0 < 8 or image.shape[:2] != (cam.height, cam.width):
        return {}
    ys, xs = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    pix = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], axis=1)
    dirs = (pix @ np.linalg.inv(cam.K).T) @ cam.R  # kamera ışını → dünya: Rᵀ·d
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    t_hit, prim, uv = vis.intersect(np.hstack([np.broadcast_to(cam.center, dirs.shape), dirs]))
    hit = np.isfinite(t_hit)
    fid = np.where(hit, prim, 0).astype(np.int64)
    bary = np.stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
    level_px = np.where(hit, (bary * basin[faces[fid]]).sum(axis=1), 0.0)
    pts = cam.center[None, :] + dirs * np.where(hit, t_hit, 0.0)[:, None]
    shape = xs.shape
    pocket = (hit & pocket_face[fid]).reshape(shape)
    if not pocket.any():
        return {}
    depth = ((pts - cam.center[None, :]) @ cam.R[2]).reshape(shape)
    mm_px = float(np.median(depth[pocket])) / float(cam.K[0, 0]) * 1000.0
    px_mm2 = mm_px**2
    hit2 = hit.reshape(shape)
    r = max(1, round(NOSTRIL_SEARCH_MM / mm_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    region = (cv2.dilate(pocket.astype(np.uint8), kernel) > 0) & hit2
    crop = np.ascontiguousarray(image[y0 : y1 + 1, x0 : x1 + 1])
    lab = cv2.cvtColor(cv2.GaussianBlur(crop.astype(np.float32) / 255.0, (0, 0), 1.0), cv2.COLOR_RGB2Lab)
    light = lab[..., 0]
    if int(region.sum()) < 20:
        return {}
    dark = region & (light < _otsu(light[region]))
    level = level_px.reshape(shape)
    right = hit2 & (pts[:, 0].reshape(shape) < split_x)
    out: dict[int, _SideEvidence] = {}
    for side, side_mask in ((0, right), (1, hit2 & ~right)):
        if int((pocket & side_mask).sum()) * px_mm2 < NOSTRIL_BLOB_MM2[0]:
            continue  # bu yanın cebi bu görünümden görünmüyor
        n, labels, stats, _ = cv2.connectedComponentsWithStats((dark & side_mask).astype(np.uint8), 8)
        if n <= 1:
            continue
        j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        blob = labels == j
        area = float(blob.sum()) * px_mm2
        if not NOSTRIL_BLOB_MM2[0] <= area <= NOSTRIL_BLOB_MM2[1]:
            continue
        skin = region & side_mask & ~dark
        if not skin.any() or float(np.median(light[skin]) - np.median(light[blob])) < NOSTRIL_MIN_CONTRAST:
            continue
        inter = np.array([float((blob & (level > t) & side_mask).sum()) for t in NOSTRIL_TAU_GRID]) * px_mm2
        union = np.array([float((blob | ((level > t) & side_mask)).sum()) for t in NOSTRIL_TAU_GRID]) * px_mm2
        model_default = (level > NOSTRIL_DEFAULT_TAU) & side_mask
        out[side] = _SideEvidence(
            photo=area,
            inter=inter,
            union=union,
            inter_default=float((blob & model_default).sum()) * px_mm2,
            union_default=float((blob | model_default).sum()) * px_mm2,
            colors=crop[blob].astype(np.float32),
        )
    return out


def fit_nostril_opening(
    vertices: np.ndarray,
    faces: np.ndarray,
    ao: np.ndarray,
    views: Sequence[tuple[Camera, np.ndarray]],
    vis: Visibility,
) -> NostrilOpening | None:
    """Yan başına delik eşiği ve delik rengi; kanıt yetersizse None. ao: (V,) vertex örtmesi
    (projection.flame_nostril_cavity; aday olmayan vertex'lerde 0)."""
    vertices = np.asarray(vertices, np.float64)
    faces = np.asarray(faces, np.int64)
    pocket_v = np.flatnonzero(default_weight(ao) > 0.5)
    split_x = _split_x(vertices[pocket_v, 0]) if len(pocket_v) >= 4 else None
    if split_x is None:
        return None
    pocket_face = np.isin(faces, pocket_v).sum(axis=1) >= 2
    basin = _basin(vertices, faces, ao, pocket_v)
    cand = np.flatnonzero(ao > 0)
    n_tau = len(NOSTRIL_TAU_GRID)
    inter, union = np.zeros((2, n_tau)), np.zeros((2, n_tau))
    inter_d, union_d = np.zeros(2), np.zeros(2)
    counts = [0, 0]
    photo_colors: list[np.ndarray] = []
    video_colors: list[np.ndarray] = []
    for cam, image in views:
        evidence = _view_evidence(cam, image, vertices, faces, basin, cand, pocket_face, split_x, vis)
        for side, ev in evidence.items():
            inter[side] += ev.inter
            union[side] += ev.union
            inter_d[side] += ev.inter_default
            union_d[side] += ev.union_default
            counts[side] += 1
            (video_colors if cam.view.startswith("video_") else photo_colors).append(ev.colors)
    valid = [c >= NOSTRIL_MIN_VIEWS for c in counts]
    if not any(valid):
        log.info("burun deliği açıklığı: yeterli görünüm yok (sağ %d, sol %d); varsayılan eşik", *counts)
        return None
    iou = inter / np.maximum(union, 1e-9)
    best = [int(np.argmax(iou[s])) for s in (0, 1)]
    taus = [NOSTRIL_TAU_GRID[best[s]] for s in (0, 1)]
    for s in (0, 1):  # kanıtı az olan yan ötekinin eşiğini alır (delikler aynı çukur topolojisinde)
        if not valid[s]:
            taus[s], best[s] = taus[1 - s], best[1 - s]
    colors = photo_colors or video_colors
    hole_rgb = np.median(np.concatenate(colors, axis=0), axis=0).astype(np.float32) if colors else None
    opening = NostrilOpening(
        split_x=split_x,
        tau=(taus[0], taus[1]),
        basin=basin,
        hole_rgb=hole_rgb,
        views=(counts[0], counts[1]),
        iou=(float(iou[0, best[0]]), float(iou[1, best[1]])),
        iou_default=tuple(float(i / max(u, 1e-9)) for i, u in zip(inter_d, union_d, strict=True)),
    )
    log.info(
        "burun deliği açıklığı: örtme eşiği sağ %.3f sol %.3f (eski %.2f), görünüm %d/%d, IoU sağ %.2f → %.2f "
        "sol %.2f → %.2f, delik rengi %s",
        opening.tau[0],
        opening.tau[1],
        NOSTRIL_DEFAULT_TAU,
        *opening.views,
        opening.iou_default[0],
        opening.iou[0],
        opening.iou_default[1],
        opening.iou[1],
        None if hole_rgb is None else np.round(hole_rgb).astype(int).tolist(),
    )
    return opening
