"""Benzerlik ölçüleri: saf sayısal işlevler, G/Ç yok. Sahip: Eren.

docs/benzerlik_plani.md §2.2. Girdiler numpy dizileridir. Hiçbir işlev görüntü yazmaz ya da göstermez.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- renk

# sRGB (IEC 61966-2-1) doğrusal → XYZ ve D65 beyaz noktası
_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_D65_WHITE = np.array([0.95047, 1.0, 1.08883])


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0–1) → doğrusal ışık (0–1). Biçim korunur."""
    c = np.clip(np.asarray(rgb, np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Doğrusal ışık → sRGB (0–1; 1'in üstü kırpılır). Biçim korunur."""
    c = np.clip(np.asarray(linear, np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0–1, son eksen R, G, B) → CIE L*a*b* (D65). Biçim korunur."""
    xyz = srgb_to_linear(rgb) @ _SRGB_TO_XYZ.T / _D65_WHITE
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1
    )


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 renk farkı (kL = kC = kH = 1). Sharma, Wu ve Dalal (2005) formülü; son eksen L, a, b."""
    L1, a1, b1 = np.moveaxis(np.asarray(lab1, np.float64), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(lab2, np.float64), -1, 0)
    c_bar7 = ((np.hypot(a1, b1) + np.hypot(a2, b2)) / 2) ** 7
    g = 0.5 * (1 - np.sqrt(c_bar7 / (c_bar7 + 25.0**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    chroma_zero = c1p * c2p == 0

    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(chroma_zero, 0.0, dh)
    d_l = L2 - L1
    d_c = c2p - c1p
    d_h = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh) / 2)

    l_bar = (L1 + L2) / 2
    c_bar = (c1p + c2p) / 2
    h_sum = h1p + h2p
    h_bar = np.where(
        np.abs(h1p - h2p) <= 180, h_sum / 2, np.where(h_sum < 360, (h_sum + 360) / 2, (h_sum - 360) / 2)
    )
    h_bar = np.where(chroma_zero, h_sum, h_bar)
    t = (
        1
        - 0.17 * np.cos(np.radians(h_bar - 30))
        + 0.24 * np.cos(np.radians(2 * h_bar))
        + 0.32 * np.cos(np.radians(3 * h_bar + 6))
        - 0.20 * np.cos(np.radians(4 * h_bar - 63))
    )
    d_theta = 30 * np.exp(-(((h_bar - 275) / 25) ** 2))
    c_bar7p = c_bar**7
    r_c = 2 * np.sqrt(c_bar7p / (c_bar7p + 25.0**7))
    s_l = 1 + 0.015 * (l_bar - 50) ** 2 / np.sqrt(20 + (l_bar - 50) ** 2)
    s_c = 1 + 0.045 * c_bar
    s_h = 1 + 0.015 * c_bar * t
    r_t = -np.sin(np.radians(2 * d_theta)) * r_c
    return np.sqrt((d_l / s_l) ** 2 + (d_c / s_c) ** 2 + (d_h / s_h) ** 2 + r_t * (d_c / s_c) * (d_h / s_h))


# ---------------------------------------------------------------- keskinlik

SHARPNESS_SIGMA_PX = 0.8  # scripts/arsiv/photo_consistency.py (6 Aralık ölçümü) ile aynı tanım


def laplace_energy(lightness: np.ndarray) -> np.ndarray:
    """|Laplace| enerji haritası: L* kanalında Gauss (σ = 0,8 px) sonrası mutlak Laplace."""
    import cv2

    blurred = cv2.GaussianBlur(np.asarray(lightness, np.float32), (0, 0), SHARPNESS_SIGMA_PX)
    return np.abs(cv2.Laplacian(blurred, cv2.CV_32F))


def sharpness_ratio(model_l: np.ndarray, photo_l: np.ndarray, mask: np.ndarray, min_px: int) -> float | None:
    """Modelin Laplace enerjisinin fotoğrafınkine oranı (1'e yakın iyi, düşük = bulanık). Maske kenardan uzak
    tutulmalı: çizimin boş arka planı kenarda sahte enerji yaratır."""
    if int(mask.sum()) < min_px:
        return None
    photo = float(laplace_energy(photo_l)[mask].mean())
    if photo <= 1e-6:
        return None
    return float(laplace_energy(model_l)[mask].mean()) / photo


# ---------------------------------------------------------------- silüet


def masked_iou(a: np.ndarray, b: np.ndarray, care: np.ndarray) -> float | None:
    """care içindeki piksellerde |a ∩ b| / |a ∪ b|."""
    a, b = a & care, b & care
    union = int((a | b).sum())
    return None if union == 0 else int((a & b).sum()) / union


def largest_component(mask: np.ndarray) -> np.ndarray:
    """En büyük bağlı bileşen, 5×5 kapanışla (texture/profile_align.py ile aynı temizlik)."""
    import cv2

    m = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 2:
        m = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0


def front_contour(mask: np.ndarray, face_right: bool) -> tuple[np.ndarray, np.ndarray]:
    """Profilde satır başına yüz yönündeki en uç maske pikseli: (satırlar, x)."""
    rows = np.flatnonzero(mask.any(axis=1))
    sub = mask[rows]
    xs = sub.shape[1] - 1 - np.argmax(sub[:, ::-1], axis=1) if face_right else np.argmax(sub, axis=1)
    return rows.astype(np.float64), xs.astype(np.float64)


def contour_distance_px(
    model: tuple[np.ndarray, np.ndarray], photo: tuple[np.ndarray, np.ndarray], rows: tuple[float, float]
) -> tuple[float, float] | None:
    """İki ön kontur arasındaki en yakın nokta uzaklığı (px), yalnız [üst, alt] satırlarında: (simetrik ortalama,
    en büyük). En büyük, bandın ortalamasında seyrelen yerel farkı (ör. yalnız burun ucu) gösterir.

    Satır başına yatay fark yerine en yakın nokta: burun ucunun altında kontur yataya döner, orada küçük bir
    dikey kayma büyük yatay fark gibi görünürdü."""
    from scipy.spatial import cKDTree

    lo, hi = rows
    pts = []
    for r, x in (model, photo):
        sel = (r >= lo) & (r <= hi)
        pts.append(np.stack([x[sel], r[sel]], axis=1))
    if min(len(p) for p in pts) < 5:
        return None
    d_mp = cKDTree(pts[1]).query(pts[0])[0]
    d_pm = cKDTree(pts[0]).query(pts[1])[0]
    return float((d_mp.mean() + d_pm.mean()) / 2), float(max(d_mp.max(), d_pm.max()))


def contour_offset_px(
    model: tuple[np.ndarray, np.ndarray],
    photo: tuple[np.ndarray, np.ndarray],
    rows: tuple[float, float],
    face_right: bool,
) -> float | None:
    """Ortak satırlarda ortalama işaretli yatay fark (px): + = modelin konturu fotoğrafınkinden önde."""
    lo, hi = rows
    m = {int(r): x for r, x in zip(*model, strict=True) if lo <= r <= hi}
    p = {int(r): x for r, x in zip(*photo, strict=True) if lo <= r <= hi}
    common = sorted(m.keys() & p.keys())
    if len(common) < 5:
        return None
    sign = 1.0 if face_right else -1.0
    return float(np.mean([sign * (m[r] - p[r]) for r in common]))


# ---------------------------------------------------------------- mesh geometrisi


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Benzerlik dönüşümü (ölçek, dönme, öteleme): dst ≈ s·R·src + t (Umeyama 1991)."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    s0, d0 = src - mu_s, dst - mu_d
    u, sv, vt = np.linalg.svd(d0.T @ s0 / len(src))
    sign = np.diag([1.0] * (src.shape[1] - 1) + [float(np.sign(np.linalg.det(u @ vt)) or 1.0)])
    rot = u @ sign @ vt
    scale = float(np.trace(np.diag(sv) @ sign) / max(float((s0**2).sum() / len(src)), 1e-18))
    return scale, rot, mu_d - scale * rot @ mu_s


def similarity_align(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """src'yi dst'ye Umeyama ile oturtur ve oturmuş src'yi döndürür."""
    scale, rot, shift = umeyama(src, dst)
    return scale * src @ rot.T + shift


def boundary_loops(faces: np.ndarray) -> int:
    """Sınır kenarlarının (tek yüzün kullandığı) bağlı bileşen sayısı: her delik ya da açık kenar bir döngü."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    faces = np.asarray(faces, np.int64)
    corners = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(corners, axis=0, return_counts=True)
    border = edges[counts == 1]
    if len(border) == 0:
        return 0
    verts = np.unique(border)
    i, j = np.searchsorted(verts, border[:, 0]), np.searchsorted(verts, border[:, 1])
    graph = coo_matrix((np.ones(len(border)), (i, j)), shape=(len(verts), len(verts)))
    return int(connected_components(graph, directed=False)[0])
