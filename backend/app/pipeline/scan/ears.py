"""Kulağın biçimi, taramadan (Faz 2). Sahip: Eren.

Oturtma kulağı görmez: yüz noktaları kulakta yoktur, FLAME'in şekil bileşenleri kulağı neredeyse hiç değiştirmez. Modelin
kulağı bu yüzden herkeste aynı hazır kulaktı. Taramanın kulağında ise binlerce deri noktası var. Giriş noktası fit_ears,
kulak başına:

1. Benzerlik (_place, _similarity): kepçe tek parça ötelenir, döner ve ölçeklenir; tarama noktası → üçgen düzlemi
   eşlemesi, 9 başlangıçtan. Ölçek ve dönmenin önseli insanlardaki yayılımdır; seçilen sonuç hem taramaya yakın hem
   olağan olandır. Önselsiz arama yanlış yere takılıyordu (Eren'in kulakları: ölçek 0,80, dönme 19–20°).
2. Yumuşak alan (_smooth_field): kalan fark, uzayda yumuşak bir kayma alanıyla kapanır (Gauss süreci önseli,
   FIELD_SCALES). Taramanın gürültüsü kıvrım sanılmasın diye bütün noktalar FIELD_POINTS bağımsız nokta kadar sayılır.
3. Denetim: kepçenin yeterince büyük kısmı taramada görünmüyorsa (saç örtüyor), artık büyükse, kayma akla yatkın
   değilse ya da üçgen ters dönüyorsa kulak oturtulmaz: biçimi olduğu gibi kalır.

Kepçenin kökü (ROOT_M) onunla birlikte kayar. Çevredeki deriyi kulağa hair.tuck_scalp bağlar.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

ROOT_M = 0.005  # kepçeye (şablonda) bundan yakın deri kulağın köküdür: kulak arkası oluğu, ince üçgenler
AROUND_M = 0.05  # kulağın ortasından bu uzaklıktaki deri noktaları
MIN_POINTS = 500
NORMAL_MIN_COS = 0.5  # nokta ile üçgenin normali: kepçenin arka yüzü öne eşlenmesin
# Benzerlik. Önsel: yetişkinde kulak boyu ~62 ± 4,5 mm, kepçenin eğimi ve açıklığı ± 6–9°. Hazır kulakla gerçeğin farkı
# (SIMILARITY_NOISE_M) birkaç milimetrelik parçalar hâlinde değişir: bütün noktalar SIMILARITY_POINTS bağımsız ölçüdür.
SCALE_SPREAD = 0.08
ROTATION_SPREAD_DEG = 8.0
SIMILARITY_NOISE_M = 0.0015
SIMILARITY_POINTS = 25.0
# Başlangıçlar (öteleme), arama ve ince ayar: (eşleme erişiminin başı ve sonu, tur). 32 yapay kulakta (FLAME'in rastgele
# kişileri, bozulmuş biçim) yeri 4 mm'den iyi bulunan: 29; üst dörtte biri saçla örtülüyken 30, yarısı örtülüyken 29.
START_Y_M = (-0.008, 0.0, 0.008)
START_Z_M = (-0.010, 0.0, 0.010)
SEARCH_POINTS = 1500
SEARCH = (0.012, 0.004, 15)
REFINE = (0.006, 0.004, 25)
# Yumuşak alan: (uzaklık ölçeği, tipik kayma) çiftleri; nokta gürültüsü; bağımsız sayılan nokta sayısı. Yapay kulaklarda (24)
# FIELD_POINTS 100–1500 arasında ve FIELD_SCALES'e üçüncü ölçek eklenince yüzey hatası değişmiyor (0,18–0,21 mm).
FIELD_SCALES = ((0.020, 0.003), (0.010, 0.0015))
FIELD_NOISE_M = 0.0007
FIELD_POINTS = 300.0
FIELD_REACHES_M = (0.007, 0.005, 0.004, 0.003)
FIELD_ROUNDS = 8
FIELD_MODES = 200
# Matris işleri torch'ta, bu kadar iş parçacığıyla: numpy'nin bütün çekirdekleri kullanan çözücüsü yan işle (Open3D, saç
# yüzeyinin sadeleşmesi) çakışıyordu. 24 çekirdekte _field_modes 0,2–3,8 sn, şimdi 0,04; sonuç yuvarlamaya kadar aynı.
ALGEBRA_THREADS = 6
ROBUST_M = 0.0015  # bundan büyük artıklı noktanın ağırlığı düşer (saç teli, küpe)
SUPPORT_CAP_M = 0.005  # yüzey noktasının taramaya uzaklığı en çok bu sayılır (taramanın görmediği yer)
# Denetim
COVER_M = 0.0015
COVER_MIN_SHARE = 0.5
MAX_RESIDUAL_M = 0.0008  # kulağa eşlenen noktaların yüzeye uzaklığının medyanı
MAX_MOVE_M = 0.025


@dataclass
class EarFit:
    """Bir kulağın taramaya oturması."""

    ids: np.ndarray  # (K,) kulağın vertex'leri: kepçe ve kökü
    move: np.ndarray | None  # (K, 3) kayma, metre; None: oturmadı (info["skipped"])
    info: dict[str, Any] = field(default_factory=dict)


def _scene(v: np.ndarray, f: np.ndarray) -> Any:
    from app.pipeline.scan.hair import _scene as make

    return make(v, f)


def _pairs(
    v: np.ndarray, f: np.ndarray, points: np.ndarray, normals: np.ndarray, usable: np.ndarray, reach: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Noktaların en yakın üçgenleri. Dönen: eşlenen noktalar (bool), üçgen, barisentrik, en yakın nokta. usable: (F,)
    eşlenebilir üçgenler."""
    import open3d as o3d

    ans = _scene(v, f).compute_closest_points(o3d.core.Tensor(points.astype(np.float32)))
    tri = ans["primitive_ids"].numpy().astype(np.int64)
    uv = ans["primitive_uvs"].numpy().astype(np.float64)
    near = ans["points"].numpy().astype(np.float64)
    face_n = ans["primitive_normals"].numpy().astype(np.float64)
    ok = usable[tri] & (np.linalg.norm(points - near, axis=1) < reach)
    ok &= np.einsum("ij,ij->i", face_n, normals) > NORMAL_MIN_COS
    return ok, tri, np.stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1), near


Pose = tuple[float, np.ndarray, np.ndarray]  # ölçek, dönme (3, 3), öteleme (3,)


def _posed(x: np.ndarray, center: np.ndarray, pose: Pose) -> np.ndarray:
    scale, rot, move = pose
    return scale * (x - center) @ rot.T + center + move


def _angle_deg(rot: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(rot) - 1.0), -1.0, 1.0))))


def _similarity(
    v: np.ndarray,
    f: np.ndarray,
    ear: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    usable: np.ndarray,
    start: Pose,
    schedule: tuple[float, float, int],
) -> Pose | None:
    """Kepçeyi (ear: vertex'leri) noktalara oturtan benzerlik dönüşümü, ortası çevresinde; eşlenen nokta azsa None.
    usable: (F,) eşlenebilir üçgenler; schedule: eşleme erişiminin başı ve sonu (metre), tur sayısı."""
    import cv2

    center = v[ear].mean(axis=0)
    scale, rot, move = start
    prior = np.array([0.0] * 3 + [1.0 / np.radians(ROTATION_SPREAD_DEG)] * 3 + [1.0 / SCALE_SPREAD]) ** 2
    out = v.copy()
    first, last, rounds = schedule
    for i in range(rounds):
        out[ear] = _posed(v[ear], center, (scale, rot, move))
        reach = first + (last - first) * i / max(rounds - 1, 1)
        ok, _, _, near = _pairs(out, f, points, normals, usable, reach)
        if ok.sum() < 50:
            return None
        n = normals[ok]
        gap = np.einsum("ij,ij->i", points[ok] - near[ok], n)
        w = SIMILARITY_POINTS / (SIMILARITY_NOISE_M**2 * len(gap)) / (1.0 + (gap / SIMILARITY_NOISE_M) ** 2)
        arm = near[ok] - center - move
        jac = np.concatenate([n, np.cross(arm, n), np.einsum("ij,ij->i", n, arm)[:, None]], axis=1)
        now = np.concatenate([np.zeros(3), cv2.Rodrigues(rot)[0].ravel(), [np.log(scale)]])
        weighted = (jac * w[:, None]).T
        step = np.linalg.solve(weighted @ jac + np.diag(prior + 1e-6), weighted @ gap - prior * now)
        scale, rot, move = scale * np.exp(step[6]), cv2.Rodrigues(step[3:6])[0] @ rot, move + step[:3]
        if reach == last and np.abs(step).max() < 1e-5:
            break
    return float(scale), rot, move


def _place(
    v: np.ndarray, f: np.ndarray, ear: np.ndarray, outward: np.ndarray, points: np.ndarray, normals: np.ndarray
) -> Pose | None:
    """Kepçenin taramadaki yeri, eğimi ve boyu. Başlangıçlar seyrek noktalarla denenir; dışa bakan vertex'leri noktalara
    en yakın, ölçeği ve dönmesi en olağan sonuç bütün noktalarla ince ayarlanır."""
    from app.pipeline.scan.hair import _vertex_normals

    usable = np.isin(f, ear).all(axis=1)
    center = v[ear].mean(axis=0)
    few = np.linspace(0, len(points) - 1, min(SEARCH_POINTS, len(points))).astype(np.int64)
    best, best_cost = None, np.inf
    for dy, dz in product(START_Y_M, START_Z_M):
        start = (1.0, np.eye(3), np.array([0.0, dy, dz]))
        pose = _similarity(v, f, ear, points[few], normals[few], usable, start, SEARCH)
        if pose is None:
            continue
        moved = v.copy()
        moved[ear] = _posed(v[ear], center, pose)
        gap = _support(points, normals, moved[outward], _vertex_normals(moved, f)[outward], SUPPORT_CAP_M)
        cost = SIMILARITY_POINTS * float((gap**2).mean()) / SIMILARITY_NOISE_M**2
        cost += (np.log(pose[0]) / SCALE_SPREAD) ** 2 + (_angle_deg(pose[1]) / ROTATION_SPREAD_DEG) ** 2
        if cost < best_cost:
            best, best_cost = pose, cost
    return None if best is None else _similarity(v, f, ear, points, normals, usable, best, REFINE)


def _support(points: np.ndarray, normals: np.ndarray, v: np.ndarray, n: np.ndarray, cap: float) -> np.ndarray:
    """(K,) yüzey noktalarının (v, n) normali uyan en yakın tarama noktasına uzaklığı, en çok cap."""
    from scipy.spatial import cKDTree

    d, nn = cKDTree(points).query(v, k=min(8, len(points)), distance_upper_bound=cap)
    d, nn = d.reshape(len(v), -1), nn.reshape(len(v), -1)
    cos = np.einsum("ijk,ik->ij", normals[np.minimum(nn, len(points) - 1)], n)
    return np.where(np.isfinite(d) & (cos > NORMAL_MIN_COS), d, cap).min(axis=1)


def _field_modes(x: np.ndarray) -> np.ndarray:
    """(K, r) yumuşak kayma alanının modları: önsel kovaryans Σ σ² exp(−d²/2ℓ²)."""
    import torch

    d2 = ((x[:, None] - x[None]) ** 2).sum(axis=-1)
    prior = sum(sigma**2 * np.exp(-d2 / (2.0 * scale**2)) for scale, sigma in FIELD_SCALES)
    value, vector = (x.numpy() for x in torch.linalg.eigh(torch.from_numpy(prior)))
    value, vector = value[::-1][:FIELD_MODES], vector[:, ::-1][:, :FIELD_MODES]
    keep = value > 1e-6 * value[0]
    return vector[:, keep] * np.sqrt(value[keep])


def _smooth_field(
    v: np.ndarray,
    f: np.ndarray,
    ids: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    usable: np.ndarray,
    weight: float,
) -> np.ndarray:
    """v[ids]'in yumuşak alanla kaymış konumları. Önsel, toplam kaymaya uygulanır: tur sayısı arttıkça katılık gevşemez."""
    import torch

    modes = _field_modes(v[ids])
    r = modes.shape[1]
    basis = torch.from_numpy(np.concatenate([modes, np.zeros((1, r))]))  # son satır: kulağın dışındaki köşe kaymaz
    row = np.full(len(v), len(ids))
    row[ids] = np.arange(len(ids))
    coef = torch.zeros(3 * r, dtype=torch.float64)
    out = v.copy()
    for reach in FIELD_REACHES_M:
        for _ in range(FIELD_ROUNDS):
            ok, tri, bary, near = _pairs(out, f, points, normals, usable, reach)
            if ok.sum() < 50:
                return out[ids]
            n = normals[ok]
            gap = np.einsum("ij,ij->i", points[ok] - near[ok], n)
            w = weight / (FIELD_NOISE_M**2 * len(gap)) / (1.0 + (gap / ROBUST_M) ** 2)
            corners = basis[torch.from_numpy(row[f[tri[ok]]])]
            local = torch.einsum("ij,ijr->ir", torch.from_numpy(bary[ok]), corners)
            jac = torch.cat([local * torch.from_numpy(n[:, [k]]) for k in range(3)], dim=1)
            weighted = (jac * torch.from_numpy(w)[:, None]).T
            chol = torch.linalg.cholesky(weighted @ jac + torch.eye(3 * r, dtype=torch.float64))
            rhs = weighted @ (torch.from_numpy(gap) + jac @ coef)
            new = torch.cholesky_solve(rhs[:, None], chol)[:, 0]
            step = float((basis @ (new - coef).reshape(3, r).T).abs().max())
            coef = new
            out[ids] = v[ids] + (basis[:-1] @ coef.reshape(3, r).T).numpy()
            if step < 2e-5:
                break
    return out[ids]


def _face_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    return np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])


def _fit_ear(
    v: np.ndarray,
    f: np.ndarray,
    pinna: np.ndarray,
    ids: np.ndarray,
    outward: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Bir kulak: ids'in kayması (K, 3) ve rapor; oturmadıysa None ve sebebi (info["skipped"])."""
    from app.pipeline.scan.hair import _vertex_normals

    ear = np.flatnonzero(pinna)
    around = np.linalg.norm(points - v[ear].mean(axis=0), axis=1) < AROUND_M
    points, normals = points[around], normals[around]
    info: dict[str, Any] = {"points": len(points)}
    if len(points) < MIN_POINTS:
        return None, info | {"skipped": "nokta az"}
    pose = _place(v, f, ear, outward, points, normals)
    if pose is None:
        return None, info | {"skipped": "eşlenmedi"}
    placed = v.copy()
    placed[ids] = _posed(v[ids], v[ear].mean(axis=0), pose)
    info |= {"scale": round(pose[0], 3), "rotation_deg": round(_angle_deg(pose[1]), 1)}

    # Yumuşak alan; üçgen ters dönerse daha katısı
    whole = np.isin(f, ids).all(axis=1)
    before = _face_normals(_posed(v, v[ear].mean(axis=0), pose), f[whole])
    out = placed.copy()
    for weight in (FIELD_POINTS, 0.3 * FIELD_POINTS, 0.1 * FIELD_POINTS):
        out[ids] = _smooth_field(placed, f, ids, points, normals, whole, weight)
        turn = np.einsum("ij,ij->i", _face_normals(out, f[whole]), before)
        info |= {"field_points": weight, "flipped": int((turn <= 0).sum())}
        if not info["flipped"]:
            break

    ok, _, _, closest = _pairs(out, f, points, normals, pinna[f].all(axis=1), FIELD_REACHES_M[-1])
    residual = np.linalg.norm(points[ok] - closest[ok], axis=1) if ok.any() else np.array([np.inf])
    n = _vertex_normals(out, f)
    cover = float((_support(points, normals, out[outward], n[outward], SUPPORT_CAP_M) < COVER_M).mean())
    move = out[ids] - v[ids]
    size = np.linalg.norm(move, axis=1)
    info |= {
        "residual_mm": [round(float(x) * 1000.0, 2) for x in np.percentile(residual, [50, 90])],
        "covered": round(cover, 2),
        "move_mm": [round(float(x) * 1000.0, 1) for x in np.percentile(size, [50, 100])],
    }
    for bad, why in (
        (info["flipped"], "ters üçgen"),
        (cover < COVER_MIN_SHARE, "kulağın çoğu görünmüyor"),
        (not np.median(residual) <= MAX_RESIDUAL_M, "artık büyük"),
        (not size.max() <= MAX_MOVE_M, "kayma büyük"),
    ):
        if bad:
            return None, info | {"skipped": why}
    return move, info


def fit_ears(
    vertices: np.ndarray, faces: np.ndarray, points: np.ndarray | None, normals: np.ndarray | None
) -> list[EarFit]:
    """Sol ve sağ kulağın taramanın deri noktalarına (points, normals: hair.skin_evidence, kanonik çerçeve) oturması.
    faces: göz küresiz kafa."""
    import torch
    from scipy.spatial import cKDTree

    from app.pipeline.fitting.eyelids import EYEBALL_FIRST_VERTEX
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.scan.hair import _pinna, _vertex_normals

    v, f = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    template = load_flame_data().v_template.astype(np.float64)
    pinna = _pinna(template, f)
    n = _vertex_normals(v, f)
    fits = []
    threads = torch.get_num_threads()
    torch.set_num_threads(min(ALGEBRA_THREADS, threads))
    try:
        for sign in (1.0, -1.0):
            t0 = time.perf_counter()
            side = pinna & (sign * template[:, 0] > 0)
            ids = np.flatnonzero(cKDTree(template[side]).query(template[:EYEBALL_FIRST_VERTEX])[0] < ROOT_M)
            move, info = None, {"skipped": "nokta az"}
            if points is not None and normals is not None and len(points):
                try:
                    move, info = _fit_ear(v, f, side, ids, side & (sign * n[:, 0] > 0.2), points, normals)
                except Exception:
                    log.exception("kulak taramaya oturtulamadı; biçimi olduğu gibi kalıyor")
                    info = {"skipped": "hata"}
            fits.append(EarFit(ids, move, info | {"seconds": round(time.perf_counter() - t0, 2)}))
    finally:
        torch.set_num_threads(threads)
    return fits
