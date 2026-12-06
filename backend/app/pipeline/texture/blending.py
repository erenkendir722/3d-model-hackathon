"""Renk örnekleme, harmanlama ve dolgu. Sahip: Eren.

v1: ağırlıklı ortalama. v2 (1/2): renk eşitleme, L*a*b* (BURUN_TEXTURE_EQUALIZE).
TODO(Eren, v2 2/2): Laplacian piramidi (çok bantlı, dikişsiz).
Dolgu: push-pull; görülmeyen bölgeler ve UV adalarının çevresi (padding) komşu renklerle dolar.
"""

from dataclasses import dataclass

import numpy as np

# Renk eşitleme sınırları: yanlış örtüşme (ör. saç/arka plan) dokuyu bozmasın diye düzeltme kırpılır.
MIN_OVERLAP_TEXELS = 500
MAX_OVERLAP_SAMPLES = 200_000
L_GAIN_RANGE = (0.7, 1.4)
AB_SHIFT_MAX = 12.0


@dataclass(frozen=True)
class ColorCorrection:
    """Bir görünümün rengini referansa uyduran düzeltme: L çarpanı, a ve b kayması (L*a*b*)."""

    l_gain: float = 1.0
    a_shift: float = 0.0
    b_shift: float = 0.0

    @property
    def is_identity(self) -> bool:
        return self.l_gain == 1.0 and self.a_shift == 0.0 and self.b_shift == 0.0


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    import cv2

    unit = (np.asarray(rgb, np.float32) / 255.0).reshape(-1, 1, 3)
    return cv2.cvtColor(unit, cv2.COLOR_RGB2Lab).reshape(-1, 3)


def _to_rgb(lab: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(lab.astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_Lab2RGB).reshape(-1, 3) * 255.0


def color_correction(reference_rgb: np.ndarray, view_rgb: np.ndarray) -> ColorCorrection:
    """Aynı texel'lerin iki rengi (M, 3) → görünümü referansa yaklaştıran düzeltme. Medyan: aykırıya dayanıklı."""
    if len(reference_rgb) < MIN_OVERLAP_TEXELS:
        return ColorCorrection()
    step = max(1, len(reference_rgb) // MAX_OVERLAP_SAMPLES)
    ref, new = _to_lab(reference_rgb[::step]), _to_lab(view_rgb[::step])
    l_gain = float(np.median(ref[:, 0]) / max(float(np.median(new[:, 0])), 1.0))
    a_shift = float(np.median(ref[:, 1]) - np.median(new[:, 1]))
    b_shift = float(np.median(ref[:, 2]) - np.median(new[:, 2]))
    return ColorCorrection(
        l_gain=round(float(np.clip(l_gain, *L_GAIN_RANGE)), 4),
        a_shift=round(float(np.clip(a_shift, -AB_SHIFT_MAX, AB_SHIFT_MAX)), 3),
        b_shift=round(float(np.clip(b_shift, -AB_SHIFT_MAX, AB_SHIFT_MAX)), 3),
    )


def apply_correction(rgb: np.ndarray, correction: ColorCorrection) -> np.ndarray:
    if correction.is_identity:
        return rgb
    lab = _to_lab(rgb)
    lab[:, 0] = np.clip(lab[:, 0] * correction.l_gain, 0.0, 100.0)
    lab[:, 1] += correction.a_shift
    lab[:, 2] += correction.b_shift
    return np.clip(_to_rgb(lab), 0.0, 255.0).astype(np.float32)


def sample(image: np.ndarray, px: np.ndarray) -> np.ndarray:
    """(M, 2) piksel konumundan bilineer renk örneği → (M, 3) float32."""
    import cv2

    m = len(px)
    cols = 4096  # remap haritası her eksende < 32767 olmalı → (satır, 4096) biçimine katlanır
    rows = max(1, -(-m // cols))
    padded = np.zeros((rows * cols, 2), np.float32)
    padded[:m] = px
    map_x = np.ascontiguousarray(padded[:, 0].reshape(rows, cols))
    map_y = np.ascontiguousarray(padded[:, 1].reshape(rows, cols))
    out = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, 3)[:m].astype(np.float32)


def push_pull(color: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Boş texel'leri kaba ölçekteki ortalamalarla doldurur. color (S, S, 3), covered (S, S) bool."""
    import cv2

    levels: list[tuple[np.ndarray, np.ndarray]] = []
    c = color * covered[..., None]
    w = covered.astype(np.float32)
    while min(w.shape) > 1:
        levels.append((c, w))
        h, wd = (w.shape[0] // 2) * 2, (w.shape[1] // 2) * 2
        c = c[:h, :wd].reshape(h // 2, 2, wd // 2, 2, 3).sum(axis=(1, 3))
        w = w[:h, :wd].reshape(h // 2, 2, wd // 2, 2).sum(axis=(1, 3))
    filled = c / np.maximum(w[..., None], 1e-6)
    for c_l, w_l in reversed(levels):
        up = cv2.resize(filled, (w_l.shape[1], w_l.shape[0]), interpolation=cv2.INTER_LINEAR)
        alpha = np.clip(w_l, 0, 1)[..., None]
        filled = (c_l / np.maximum(w_l[..., None], 1e-6)) * alpha + up * (1 - alpha)
    return filled


def seed_flame_back_of_head(
    texel_color: np.ndarray,
    covered: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    hair_rgb_samples: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Görülmeyen arka kafa / tepe / ense texel'lerini kişinin saç ve boyun ten rengiyle tohumlar.

    Görülen bölge ile tohumlanan arka bölge arasında ~14 mm boş geçiş kuşağı bırakılır ki `push_pull`
    sınırı çok ölçekli olarak dikişsiz kaynaştırsın.
    """
    if not covered.any():
        return texel_color, covered

    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    # 1. Saç rengi: önce segmentasyon saç maskesinden gelen örnekler, yoksa görülen üst kafa texel'leri
    if hair_rgb_samples:
        h_all = np.concatenate(hair_rgb_samples, axis=0)
        # Parlama ve gölge uçlarını kırp (%20-%75 arası doğal saç tonu)
        lum = h_all.mean(axis=1)
        lo_p, hi_p = np.percentile(lum, [20, 75])
        sel_h = h_all[(lum >= lo_p) & (lum <= hi_p)]
        hair_base = np.median(sel_h if len(sel_h) >= 10 else h_all, axis=0).astype(np.float32)
        hair_std = np.clip(np.std(sel_h if len(sel_h) >= 10 else h_all, axis=0), 3.0, 14.0).astype(np.float32)
    else:
        scalp_seen = covered & (y > 0.055)
        hair_base = (
            np.median(texel_color[scalp_seen], axis=0).astype(np.float32)
            if scalp_seen.sum() >= 20
            else np.array([48.0, 38.0, 32.0], dtype=np.float32)
        )
        hair_std = np.array([6.0, 5.0, 5.0], dtype=np.float32)

    # 2. Boyun / ense ten rengi: görülen alt yanak ve boyun texel'lerinden
    neck_seen = covered & (y < -0.055) & (y > -0.145) & (np.abs(x) < 0.065)
    if neck_seen.sum() < 30:
        neck_seen = covered & (np.abs(x) > 0.020) & (np.abs(x) < 0.055) & (y > -0.030) & (y < 0.010)
    skin_base = (
        np.median(texel_color[neck_seen], axis=0).astype(np.float32)
        if neck_seen.sum() >= 10
        else np.median(texel_color[covered], axis=0).astype(np.float32)
    )

    # 3. Görülen texel'lere en az 14 mm uzaktaki arka/tepe/ense boş texel'leri seç (push_pull geçiş kuşağı kalsın)
    unseen_idx = np.flatnonzero(~covered)
    if len(unseen_idx) == 0:
        return texel_color, covered

    from scipy.spatial import cKDTree

    seen_pts = points[covered]
    # Hız için görülen noktaları en çok ~4000 örnekle seyrelt (14 mm mesafe eşiği için fazlasıyla yeterli)
    step = max(1, len(seen_pts) // 4000)
    tree = cKDTree(seen_pts[::step])
    dists, _ = tree.query(points[unseen_idx], k=1)
    deep_unseen = unseen_idx[(dists > 0.014) & ((z[unseen_idx] < -0.025) | (y[unseen_idx] > 0.080))]
    if len(deep_unseen) == 0:
        return texel_color, covered

    zu, yu, xu = z[deep_unseen], y[deep_unseen], x[deep_unseen]
    nu_y = normals[deep_unseen, 1]
    # Ense saç çizgisi: kulak arkasında y≈-52 mm, ensenin tam arkasında y≈-82 mm
    hairline_y = -0.052 + 0.28 * np.clip(zu + 0.035, -0.12, 0.0)
    hair_alpha = np.clip((yu - (hairline_y - 0.010)) / 0.020, 0.0, 1.0)[:, None].astype(np.float32)

    # Doğal dikey saç teli dokusu + tepe-ense yumuşak gölgelenmesi (düz plastik boya gibi durmasın)
    strand_wave = (
        0.55 * np.sin(xu * 420.0 + yu * 95.0)
        + 0.45 * np.cos((xu - zu) * 610.0 + yu * 140.0)
    )[:, None].astype(np.float32)
    shade = (0.86 + 0.14 * np.clip(0.5 + 0.5 * nu_y, 0.0, 1.0))[:, None].astype(np.float32)
    hair_synth = np.clip((hair_base[None, :] + strand_wave * hair_std[None, :] * 0.55) * shade, 0.0, 255.0)
    skin_synth = np.clip(skin_base[None, :] * (0.88 + 0.10 * np.clip(0.5 + 0.5 * nu_y, 0.0, 1.0))[:, None], 0.0, 255.0)

    out_color = texel_color.copy()
    out_cov = covered.copy()
    out_color[deep_unseen] = hair_alpha * hair_synth + (1.0 - hair_alpha) * skin_synth
    out_cov[deep_unseen] = True
    return out_color, out_cov


def to_jpeg(texture: np.ndarray, quality: int = 90) -> bytes:
    import cv2

    rgb = np.clip(texture, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG kodlanamadı")
    return buf.tobytes()
