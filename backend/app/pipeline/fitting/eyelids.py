"""Göz kapağı açıklığı (Faz 1.1, docs/benzerlik_plani.md).

Oturtmanın çıktısı nötr ifadede üretilir (ψ = 0) ve oturtma kapakları ifadeyle de kapatmıyor (|ψ| ≈ 0,01;
ifade düzenlileştirmesi). Kapaklar bu yüzden FLAME şablonunun geniş açıklığında kalıyordu: gerçek Set B'de
(9 Aralık, açı başına 3 kare) model gözü fotoğraftan 2,97 mm daha açık gösteriyordu; üst kapak ~2,2 mm
yukarıda, alt kapak ~0,7 mm aşağıdaydı.

Yöntem:
- Her göz için iki kapak modu (FLAME çerçevesinde, 1 mm başına): üst kapağın orta noktaları iner ya da alt
  kapağın orta noktaları çıkar; köşeler, öbür kapak ve öbür göz yerinde kalır. Modlar FLAME ifade uzayından sırt
  bağlanımlı en küçük kareyle çözülür; böylece kapak, FLAME taramalarındaki gibi göz küresinin üstünde kayar.
  Sonra göz çevresine maskelenir: ifade uzayının ağza ve kaşa taşan kısmı atılır, göz küresi hiç oynamaz.
- Mod genlikleri (göz başına iki sayı, mm) fotoğraflardaki MediaPipe kapak noktalarına oturtmanın kameralarıyla
  uydurulur (Huber ağırlıklı en küçük kare). Her görünümde her göze bir 2B kayma da çözülür: kameranın göz
  çevresindeki küçük hizasızlığı açıklık sanılmasın. Kapak modlarıyla oynamayan köşeler kaymayı sabitler.

Çıktı yine nötr kafadır: açıklık burada ifade değil, kişinin gevşek kapak duruşu sayılır.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# MediaPipe kapak noktaları: (üst orta, alt orta, üst kenar, köşeler). Hepsi 74 noktalık gömmede var.
LID_MP: dict[str, tuple[tuple[int, ...], ...]] = {
    "right": ((159, 158), (145, 153), (246, 173), (33, 133)),  # kişinin sağ gözü (−X), FLAME eklemi 4
    "left": ((386, 385), (374, 380), (466, 398), (263, 362)),  # kişinin sol gözü (+X), FLAME eklemi 3
}
EYES = ("right", "left")
EYE_JOINT = {"right": 4, "left": 3}
EYEBALL_FIRST_VERTEX = 3931  # FLAME 2023: 3931 ve sonrası göz küreleri
EYEBALL_VERTICES = {"right": slice(4477, 5023), "left": slice(3931, 4477)}
PUSH_TOLERANCE_M = 1e-5  # bu kadarlık giriş itilmez (sayısal gürültü)
EYE_CENTER_EXCLUDE_M = 0.002  # FLAME'de göz merkezinde duran tek baş vertex'i itilmez
EXPR_START = 300  # shapedirs'te ifade bileşenlerinin başı
MODE_RIDGE = 1e-2  # ifade katsayılarına çekim (hedef mm cinsinden)
# Maske, FLAME şablonunda göz eklemi çevresinde elips (x, y yarı eksenleri; m): içinde ağırlık 1, 1,6 katında 0.
# Göz merkezinin 10 mm'den gerisi (şakak, göz çukurunun derini) hiç oynamaz.
MASK_SEMI_AXES_M = (0.020, 0.014)
MASK_FADE_RATIO = 1.6
MASK_BACK_M = (-0.010, -0.004)
STILL_WEIGHT = 1.0  # geçiş bölgesinin yerinde kalma ağırlığı (compute_lid_modes)
FIXED_WEIGHT = 10.0  # köşelerin, öbür kapağın ve öbür gözün yerinde kalma ağırlığı (hedef noktalar 1)
STILL_RATIO_MAX = 2.0  # yerinde kalma koşulu elips oranı 1,0–2,0 arasında (geçiş bölgesi ve hemen dışı)
UPPER_RANGE_MM = (-1.5, 5.0)  # + = üst kapak iner (göz kapanır)
LOWER_RANGE_MM = (-2.0, 3.0)  # + = alt kapak çıkar (göz kapanır)
AMOUNT_PRIOR = 0.05  # genliklere çekim (veri terimi mm² başına)
SHIFT_PRIOR = 0.05  # görünüm başına göz kaymasına çekim
HUBER_MM = 1.0
IRLS_ITERS = 6
MAX_YAW_DEG = 60.0  # daha yandan görünümlerde MediaPipe kapak noktaları güvenilmez
EYE_OUTWARD_DEG = 15.0  # gözün baktığı yön, kanonik +Z'den yana açı
FACING_RANGE = (0.4, 0.8)  # kameraya dönüklük (cos): altında göz sayılmaz, üstünde tam ağırlık
# Göz bölgesi kaydırma (1.8'in açığı, 9 Aralık). Gömme v4'ten sonra da modelin göz açıklığı fotoğraftakinden ~2,5 mm
# dışa kayıktı ve kantal eğimi tutmuyordu: FLAME şekil uzayı göz aralığını burnu bozmadan veremiyor (300 şekil
# bileşeni de değiştirmedi). Göz bölgesi (kapaklar, köşeler, göz küresi) yüz düzleminde kaydırılır ve göz merkezi
# çevresinde döndürülür. Görünüm başına kaymalar kamera hatasını taşımaya devam eder; bütün görünümlerde ortak kalan
# kayma, öncülü daha zayıf olan geometriye geçer.
GEOMETRY_PRIOR = 0.02  # kaydırma (mm²) ve dönme (derece²) başına
# Kaydırma ağırlığı kapak maskesinden geniş söner (elips oranı 1 → 2,2) ve göz çukurunu küreyle birlikte taşır
# (merkezin 12 mm gerisine kadar tam, 20 mm'de sıfır). Şablonda kusur sayımı (ters üçgen + sivri), iki göz içe ve
# zıt dönmeyle: kapak maskesiyle ±3 mm / 4°'de 2, ±4 mm / 6°'da 17 sivri; bu ağırlıkla 0 ve 4. Sınırlar kusursuz
# kalan zarftır.
SHIFT_FADE_RATIO = 2.2
SHIFT_BACK_M = (-0.020, -0.012)
TRANSLATE_RANGE_MM = (-3.0, 3.0)
ROTATE_RANGE_DEG = (-4.0, 4.0)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _ellipse(vertices: np.ndarray, j_regressor: np.ndarray, eye: str) -> tuple[np.ndarray, np.ndarray]:
    """(elips oranı, göz merkezine göre derinlik [m]) — FLAME çerçevesi."""
    v = np.asarray(vertices, dtype=np.float64)
    d = v - (np.asarray(j_regressor, dtype=np.float64) @ v)[EYE_JOINT[eye]]
    return np.hypot(d[:, 0] / MASK_SEMI_AXES_M[0], d[:, 1] / MASK_SEMI_AXES_M[1]), d[:, 2]


def lid_mask(vertices: np.ndarray, j_regressor: np.ndarray, eye: str) -> np.ndarray:
    """(V,) [0, 1] kapak maskesi (FLAME çerçevesi, metre). Göz küreleri 0."""
    ratio, depth = _ellipse(vertices, j_regressor, eye)
    w = _smoothstep((MASK_FADE_RATIO - ratio) / (MASK_FADE_RATIO - 1.0))
    back_zero, back_full = MASK_BACK_M
    w = w * _smoothstep((depth - back_zero) / (back_full - back_zero))
    w[EYEBALL_FIRST_VERTEX:] = 0.0
    return w


def eye_region_weight(vertices: np.ndarray, j_regressor: np.ndarray, eye: str, inner_x: float) -> np.ndarray:
    """(V,) [0, 1] göz bölgesi kaydırma ağırlığı: göz çevresinde elips, burun ortasına doğru sönümlü; o gözün
    küresi 1.

    Sönüm orta hattan iç köşeye kadar (smoothstep): iç köşe tam kayar, orta hat yerinde kalır. Böylece iki göz
    içe kayınca burun sırtı ezilmez; arada kalan doku yumuşakça sıkışır."""
    v = np.asarray(vertices, dtype=np.float64)
    joints = np.asarray(j_regressor, dtype=np.float64) @ v
    mid_x = 0.5 * float(joints[EYE_JOINT["right"], 0] + joints[EYE_JOINT["left"], 0])
    reach = max(abs(inner_x - mid_x), 1e-3)
    ratio, depth = _ellipse(v, j_regressor, eye)
    w = _smoothstep((SHIFT_FADE_RATIO - ratio) / (SHIFT_FADE_RATIO - 1.0))
    w = w * _smoothstep((depth - SHIFT_BACK_M[0]) / (SHIFT_BACK_M[1] - SHIFT_BACK_M[0]))
    w = w * _smoothstep(np.abs(v[:, 0] - mid_x) / reach)
    w[EYEBALL_FIRST_VERTEX:] = 0.0
    w[EYEBALL_VERTICES[eye]] = 1.0  # göz küresi katı taşınır
    return w


def eye_shift_modes(vertices: np.ndarray, faces: np.ndarray, j_regressor: np.ndarray) -> np.ndarray:
    """(göz, tür, V, 3) göz bölgesi modları, verilen mesh'in çerçevesinde: x kaydırma ve y kaydırma (metre / mm),
    göz merkezi çevresinde yüz düzleminde dönme (metre / derece)."""
    from app.pipeline.flame.embedding import load_mp_flame_embedding

    v = np.asarray(vertices, dtype=np.float64)
    emb = load_mp_flame_embedding()
    pos = {int(m): i for i, m in enumerate(emb.mp_indices)}
    pts = emb.evaluate_numpy(v, np.asarray(faces))
    joints = np.asarray(j_regressor, dtype=np.float64) @ v
    modes = np.zeros((len(EYES), 3, len(v), 3))
    for e, eye in enumerate(EYES):
        inner = LID_MP[eye][3][1]  # köşeler (dış, iç)
        w = eye_region_weight(v, j_regressor, eye, float(pts[pos[inner], 0]))
        rel = v - joints[EYE_JOINT[eye]]
        rad = math.radians(1.0)
        modes[e, 0, :, 0] = 0.001 * w
        modes[e, 1, :, 1] = 0.001 * w
        modes[e, 2, :, 0] = -rad * rel[:, 1] * w
        modes[e, 2, :, 1] = rad * rel[:, 0] * w
    return modes


@functools.lru_cache(maxsize=1)
def lid_modes() -> np.ndarray:
    """(göz, tür, V, 3) kapak modları, FLAME çerçevesinde metre / mm. Göz: sağ, sol; tür: üst iner, alt çıkar."""
    return compute_lid_modes(STILL_WEIGHT, FIXED_WEIGHT)


def compute_lid_modes(still_weight: float, fixed_weight: float) -> np.ndarray:
    """lid_modes'un hesabı. still_weight: maskenin geçiş bölgesinin (kaş altı, yanak üstü, burun kökü) yerinde
    kalma ağırlığı. İfade uzayında kapak tek başına oynamaz (göz kırpma yanağı ve kaşı da çeker); bu koşul
    olmadan geçiş bölgesi kapağın 1,6 katına kadar oynuyordu."""
    from app.pipeline.flame.embedding import load_mp_flame_embedding
    from app.pipeline.flame.model import load_flame_data

    data = load_flame_data()
    expr = np.asarray(data.shapedirs[:, :, EXPR_START:], dtype=np.float64)  # (V, 3, K) metre / birim ψ
    if expr.shape[2] == 0:
        raise ValueError("FLAME modelinde ifade bileşeni yok")
    emb = load_mp_flame_embedding()
    pos = {int(m): i for i, m in enumerate(emb.mp_indices)}
    faces = np.asarray(data.faces)
    head = np.arange(len(data.v_template)) < EYEBALL_FIRST_VERTEX

    def basis(mp: int) -> np.ndarray:  # (3, K): gömülü noktanın birim ψ başına yer değiştirmesi, mm
        i = pos[mp]
        bary = np.asarray(emb.bary_coords[i], dtype=np.float64)
        return 1000.0 * np.einsum("j,jck->ck", bary, expr[faces[emb.face_indices[i]]])

    modes = np.zeros((len(EYES), 2, len(data.v_template), 3))
    for e, eye in enumerate(EYES):
        upper, lower, edge, corners = LID_MP[eye]
        other = [m for group in LID_MP[EYES[1 - e]] for m in group]
        mask = lid_mask(data.v_template, data.j_regressor, eye)
        ratio, depth = _ellipse(data.v_template, data.j_regressor, eye)
        still = np.flatnonzero(head & (ratio >= 1.0) & (ratio <= STILL_RATIO_MAX) & (depth > MASK_BACK_M[0]))
        still_rows = still_weight * 1000.0 * expr[still].reshape(-1, expr.shape[2])
        for kind, (moving, sign, fixed) in enumerate(
            (
                (
                    upper,
                    -1.0,
                    (*lower, *corners, *other),
                ),  # üst kenar noktaları serbest: kapakla birlikte iner
                (lower, 1.0, (*upper, *edge, *corners, *other)),
            )
        ):
            rows = [basis(m)[1] for m in moving]  # yalnız dikey: kapak küre üstünde kayarken öne/yana serbest
            target = [sign] * len(moving)
            for m in fixed:
                rows.extend(fixed_weight * basis(m))
                target.extend([0.0, 0.0, 0.0])
            a = np.vstack([np.asarray(rows), still_rows])
            y = np.concatenate([np.asarray(target), np.zeros(len(still_rows))])
            psi = np.linalg.solve(a.T @ a + MODE_RIDGE * np.eye(a.shape[1]), a.T @ y)
            mode = mask[:, None] * np.einsum("vck,k->vc", expr, psi)
            moved = np.mean([1000.0 * (emb.evaluate_numpy(mode, faces)[pos[m], 1]) for m in moving])
            modes[e, kind] = mode / abs(moved)  # orta noktalar ortalamada tam 1 mm
    return modes


@dataclass
class EyelidResult:
    vertices: np.ndarray  # (V, 3) float32, kanonik çerçeve
    amounts_mm: dict[str, tuple[float, float]]  # göz → (üst kapak inişi, alt kapak çıkışı); + = göz kapanır
    views: list[str]  # kapak noktaları kullanılan görünümler
    residual_before_mm: float  # kapak noktalarının ortalama hatası (görünüm kayması çözülmüş)
    residual_after_mm: float
    pushed_vertices: int = 0  # göz küresinden dışarı itilen vertex sayısı (keep_outside_eyeballs)
    # göz → (x kayması mm, y kayması mm, dönme derece); kanonik çerçevede, + x = kişinin solu, + y = yukarı
    shifts: dict[str, tuple[float, float, float]] = field(default_factory=dict)


def _project(cam: dict[str, Any], pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(piksel, derinlik, d piksel / d nokta [N, 2, 3])."""
    k, r = np.asarray(cam["K"], dtype=np.float64), np.asarray(cam["R"], dtype=np.float64)
    xc = pts @ r.T + np.asarray(cam["t"], dtype=np.float64).reshape(3)
    z = xc[:, 2]
    px = np.stack([k[0, 0] * xc[:, 0] / z + k[0, 2], k[1, 1] * xc[:, 1] / z + k[1, 2]], axis=1)
    jac = np.zeros((len(pts), 2, 3))
    jac[:, 0, 0] = k[0, 0] / z
    jac[:, 0, 2] = -k[0, 0] * xc[:, 0] / z**2
    jac[:, 1, 1] = k[1, 1] / z
    jac[:, 1, 2] = -k[1, 1] * xc[:, 1] / z**2
    return px, z, jac @ r


def _solve(
    jac: list[np.ndarray],
    res: list[np.ndarray],
    weights: list[float],
    view_of: list[int],
    n_views: int,
    priors: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bir göz için genlikler (P,) ve görünüm kaymaları (n_views, 2). Girdi nokta başına: jac (2, P), res (2,) mm,
    ağırlık, görünüm sırası. priors: genlik başına öncül (varsayılan iki kapak modu). Huber ağırlıklı en küçük kare
    (IRLS)."""
    amount_prior = np.full(2, AMOUNT_PRIOR) if priors is None else np.asarray(priors, dtype=np.float64)
    p = len(amount_prior)
    n = p + 2 * n_views
    prior = np.full(n, SHIFT_PRIOR)
    prior[:p] = amount_prior
    robust = np.ones(len(res))
    theta = np.zeros(n)
    for _ in range(IRLS_ITERS):
        h, g = np.diag(prior), np.zeros(n)
        for i, (j, r) in enumerate(zip(jac, res, strict=True)):
            row = np.zeros((2, n))
            row[:, :p] = j
            row[:, p + 2 * view_of[i] : p + 2 + 2 * view_of[i]] = np.eye(2)
            w = weights[i] * robust[i]
            h += w * row.T @ row
            g += w * row.T @ r
        theta = np.linalg.solve(h, g)
        for i, (j, r) in enumerate(zip(jac, res, strict=True)):
            shift = theta[p + 2 * view_of[i] : p + 2 + 2 * view_of[i]]
            err = float(np.linalg.norm(r - j @ theta[:p] - shift))
            robust[i] = 1.0 if err <= HUBER_MM else HUBER_MM / err
    return theta[:p], theta[p:].reshape(n_views, 2)


def _residual(
    jac: list[np.ndarray],
    res: list[np.ndarray],
    weights: list[float],
    view_of: list[int],
    n_views: int,
    amounts: np.ndarray,
) -> float:
    """Genlikler sabitken görünüm kaymaları çözüldükten sonra ağırlıklı ortalama nokta hatası (mm)."""
    shifts = np.zeros((n_views, 2))
    for v in range(n_views):
        idx = [i for i in range(len(res)) if view_of[i] == v]
        total = sum(weights[i] for i in idx)
        if total > 0:
            shifts[v] = sum(weights[i] * (res[i] - jac[i] @ amounts) for i in idx) / (total + SHIFT_PRIOR)
    errs = [float(np.linalg.norm(res[i] - jac[i] @ amounts - shifts[view_of[i]])) for i in range(len(res))]
    return float(np.average(errs, weights=weights)) if errs and sum(weights) > 0 else 0.0


def fit_eyelids(fit: Any, observations: dict[str, Any] | None) -> EyelidResult | None:
    """Kapak modlarının genliklerini fotoğraflardaki kapak noktalarına uydurur. Uygun görünüm yoksa None."""
    from app.pipeline.flame.embedding import is_oblique_observation, load_mp_flame_embedding
    from app.pipeline.flame.model import load_flame_data

    rotation = getattr(fit, "frame_rotation", None)
    if rotation is None or getattr(fit, "used_template", False) or not observations:
        return None
    verts = np.asarray(fit.vertices, dtype=np.float64)
    faces = np.asarray(fit.faces)
    modes = float(fit.scale_factor) * lid_modes() @ np.asarray(rotation, dtype=np.float64).T
    j_reg = np.asarray(load_flame_data().j_regressor, dtype=np.float64)
    eye_centers = (j_reg @ verts)[[EYE_JOINT[eye] for eye in EYES]]
    side = math.sin(math.radians(EYE_OUTWARD_DEG))
    outward = {
        "right": np.array([-side, 0.0, math.cos(math.radians(EYE_OUTWARD_DEG))]),
        "left": np.array([side, 0.0, math.cos(math.radians(EYE_OUTWARD_DEG))]),
    }
    emb0 = load_mp_flame_embedding()
    shift_modes = eye_shift_modes(verts, faces, j_reg)  # (göz, 3, V, 3)
    cams = {c["view"]: c for c in fit.cameras}
    data: dict[str, tuple[list, list, list, list]] = {eye: ([], [], [], []) for eye in EYES}
    views: list[str] = []
    for slot, obs in observations.items():
        cam = cams.get(slot)
        if obs is None or cam is None or getattr(obs, "source", "mediapipe") != "mediapipe":
            continue
        if abs(float(obs.yaw)) > MAX_YAW_DEG:
            continue
        emb = emb0.for_view(is_oblique_observation(obs))
        pos = {int(m): i for i, m in enumerate(emb.mp_indices)}
        pts = emb.evaluate_numpy(verts, faces).astype(np.float64)
        mode_pts = np.stack(
            [
                [emb.evaluate_numpy(modes[e, k], faces).astype(np.float64) for k in range(2)]
                + [emb.evaluate_numpy(shift_modes[e, k], faces).astype(np.float64) for k in range(3)]
                for e in range(2)
            ]
        )  # (göz, tür: üst, alt, x, y, dönme; nokta, 3)
        px, z, dpx = _project(cam, pts)
        center = -np.asarray(cam["R"], dtype=np.float64).T @ np.asarray(cam["t"], dtype=np.float64).reshape(3)
        used = False
        for e, eye in enumerate(EYES):
            to_cam = center - eye_centers[e]
            facing = float(outward[eye] @ to_cam / np.linalg.norm(to_cam))
            weight = float(
                _smoothstep(np.array((facing - FACING_RANGE[0]) / (FACING_RANGE[1] - FACING_RANGE[0])))
            )
            if weight <= 0.0:
                continue
            jac, res, wts, view_of = data[eye]
            for mp in (m for group in LID_MP[eye] for m in group):
                i = pos[mp]
                target = np.asarray(obs.landmarks_px[mp], dtype=np.float64)
                valid = obs.valid is None or bool(obs.valid[mp])
                if not (valid and np.isfinite(target).all() and z[i] > 0):
                    continue
                mm_per_px = 1000.0 * z[i] / float(np.asarray(cam["K"])[0, 0])
                jac.append(mm_per_px * dpx[i] @ mode_pts[e, :, i].T)  # (2, 5): görüntüde mm / genlik
                res.append(mm_per_px * (target - px[i]))
                wts.append(weight)
                view_of.append(len(views))
                used = True
        if used:
            views.append(slot)
    if not views:
        return None

    out = verts.copy()
    amounts: dict[str, tuple[float, float]] = {}
    shifts: dict[str, tuple[float, float, float]] = {}
    priors = np.array([AMOUNT_PRIOR, AMOUNT_PRIOR, GEOMETRY_PRIOR, GEOMETRY_PRIOR, GEOMETRY_PRIOR])
    before, after, total = 0.0, 0.0, 0.0
    for e, eye in enumerate(EYES):
        jac, res, wts, view_of = data[eye]
        if not res:
            amounts[eye] = (0.0, 0.0)
            shifts[eye] = (0.0, 0.0, 0.0)
            continue
        raw, _ = _solve(jac, res, wts, view_of, len(views), priors)
        theta = np.array(
            [
                np.clip(raw[0], *UPPER_RANGE_MM),
                np.clip(raw[1], *LOWER_RANGE_MM),
                np.clip(raw[2], *TRANSLATE_RANGE_MM),
                np.clip(raw[3], *TRANSLATE_RANGE_MM),
                np.clip(raw[4], *ROTATE_RANGE_DEG),
            ]
        )
        amounts[eye] = (float(theta[0]), float(theta[1]))
        shifts[eye] = (float(theta[2]), float(theta[3]), float(theta[4]))
        out += theta[0] * modes[e, 0] + theta[1] * modes[e, 1]
        out += theta[2] * shift_modes[e, 0] + theta[3] * shift_modes[e, 1] + theta[4] * shift_modes[e, 2]
        weight = float(sum(wts))
        before += weight * _residual(jac, res, wts, view_of, len(views), np.zeros(5))
        after += weight * _residual(jac, res, wts, view_of, len(views), theta)
        total += weight
    pushed = keep_outside_eyeballs(verts, out)
    return EyelidResult(
        vertices=out.astype(np.float32),
        amounts_mm=amounts,
        views=views,
        residual_before_mm=before / total if total else 0.0,
        residual_after_mm=after / total if total else 0.0,
        pushed_vertices=pushed,
        shifts=shifts,
    )


def eyeball_sphere(vertices: np.ndarray, eye: str) -> tuple[np.ndarray, float]:
    """Göz küresi vertex'lerine oturtulan küre: (merkez, yarıçap), metre."""
    p = np.asarray(vertices, dtype=np.float64)[EYEBALL_VERTICES[eye]]
    a = np.c_[2.0 * p, np.ones(len(p))]
    x, *_ = np.linalg.lstsq(a, (p**2).sum(axis=1), rcond=None)
    return x[:3], float(np.sqrt(x[3] + x[:3] @ x[:3]))


def keep_outside_eyeballs(before: np.ndarray, after: np.ndarray) -> int:
    """Kapak inerken göz küresine giren vertex'leri küre merkezinden dışarı iter (yerinde değiştirir).

    İfade uzayında kapak kürenin üstünde tam kaymıyor: 3 mm inişte 7–17 vertex küreye ~1 mm daha giriyordu
    (FLAME şablonu, 9 Aralık). Bir vertex, küreye göre önceki derinliğinden (dışarıdaysa yüzeyden) daha içeri
    giremez. Küre göz bölgesi kaydırmasıyla taşındıysa derinlik taşınmış küreye göre ölçülür. Dönen: itilen
    vertex sayısı."""
    pushed = 0
    moved = np.flatnonzero(
        np.linalg.norm(after[:EYEBALL_FIRST_VERTEX] - before[:EYEBALL_FIRST_VERTEX], axis=1) > 0
    )
    for eye in EYES:
        center_before, radius = eyeball_sphere(before, eye)
        center, _ = eyeball_sphere(after, eye)  # göz bölgesi kaydırmasında küre de taşınır
        rel_before = before[moved] - center_before
        rel_after = after[moved] - center
        dist_before = np.linalg.norm(rel_before, axis=1)
        dist_after = np.linalg.norm(rel_after, axis=1)
        floor = radius + np.minimum(dist_before - radius, 0.0)
        # merkezdeki özel vertex (FLAME'de göz eklemi yerinde) ve uzaktaki vertex'ler dokunulmaz
        hit = (dist_after < floor - PUSH_TOLERANCE_M) & (dist_before > EYE_CENTER_EXCLUDE_M)
        if hit.any():
            idx = moved[hit]
            after[idx] = center + rel_after[hit] * (floor[hit] / dist_after[hit])[:, None]
            pushed += int(hit.sum())
    return pushed
