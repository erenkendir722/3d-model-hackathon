"""Doku v2 (2/2): UV uzayında çok bantlı (Laplacian piramidi) harmanlama. Sahip: Eren.

Neden: v1 ağırlıklı ortalama, görünümler arasındaki ışık ve renk farkını ağırlığın değiştiği dar bantta
dikiş olarak bırakır. Çok bantlı harmanlamada düşük frekanslar (renk, ışık) geniş bir bantta karışır.
Yüksek frekanslar (gözenek, kirpik, kaş) ise dar bantta karışır, bu yüzden bulanıklaşmaz (Burt ve Adelson, 1983).

Görünüm başına akış. Bellekte her an tek görünümün haritaları durur:
  1. Renk haritası: görünümün gördüğü texel'ler (eşitleme düzeltmesini çağıran uygular). Kalan texel'ler
     push-pull ile doldurulur; piramit, kenarda siyaha ya da komşu UV adasına keskin geçişi görmez.
  2. Ağırlık haritası: w_v / Σw. Görülmeyen texel'ler aynı maskeyle push-pull ile doldurulur. push-pull
     doğrusal olduğundan Σ_v = 1 her yerde ve her seviyede korunur. Böylece piramitte yeniden normalize
     etmek gerekmez ve tek görünümde sonuç v1 ile aynı çıkar.
  3. Rengin Laplacian piramidi ile ağırlığın Gauss piramidi kurulur ve seviye seviye birikimli toplanır.
  4. Ön kilit (göz, kaş, dudak, burun deliği): artık dışındaki bantlarda ağırlık, kilit oranında ön
     görünüme geçer. Yüksek frekans yalnız önden gelir; en kaba katman (renk ve ışık) yine harmanlanır.
Sonra piramit çöktürülür. Görülmeyen texel'leri çağıran doldurur (kafa arkası dolgusu ve push-pull).

Bellek, görünüm sayısından bağımsızdır: birikim piramidi ~(4/3)·S²·3 float32 (2048'de ~64 MB) ve tek
görünümün geçici haritaları (2048'de ~250 MB tepe).
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from app.pipeline.texture.blending import ColorCorrection
    from app.pipeline.texture.projection import Camera

log = logging.getLogger(__name__)

COARSEST_SIDE = 64  # en kaba seviyenin kenarı (texel); geçiş bandı UV'de doku boyutundan bağımsız kalır
WSUM_EPS = 1e-6  # v1 ile aynı kapsama eşiği

# (görünüm indeksi, o görünümün gördüğü texel'ler (M,) bool) → o texel'lerin rengi (K, 3), 0–255
ColorsOf = Callable[[int, np.ndarray], np.ndarray]


def default_levels(size: int) -> int:
    """2048 → 5, 1024 → 4: en kaba seviye ~64 texel."""
    return max(1, math.floor(math.log2(max(size, 2) / COARSEST_SIDE)))


def resolve_levels(size: int, levels: int | None) -> int:
    """İstenen seviye sayısı (None → varsayılan), en kaba seviye en az 2 texel kalacak biçimde kırpılır."""
    max_levels = max(0, math.floor(math.log2(max(size, 2))) - 1)
    return min(default_levels(size) if levels is None else max(0, levels), max_levels)


def lock_levels(levels: int) -> int:
    """Ön kilidin uygulandığı bant sayısı: artık (en kaba seviye) dışındaki tüm bantlar.

    2048'de en kaba seviye 64 texel'dir (FLAME UV'sinde ~10 mm): bundan ince her ayrıntı (kirpik, kapak
    çizgisi, kaş kalınlığı, dudak kenarı) yalnız önden gelir. Kayık bir yan görünüm çift kaş ya da çift
    kapak hayaleti bırakmaz. Artıktaki renk ve ışık ise harmanlanır; kilit kenarında renk dikişi olmaz.
    """
    return levels


def multiband_blend(
    texel_index: np.ndarray,
    size: int,
    weights: Sequence[np.ndarray],
    colors_of: ColorsOf,
    *,
    lock: np.ndarray | None = None,
    lock_view: int | None = None,
    levels: int | None = None,
    band_gain: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Çok bantlı harmanlama.

    texel_index: (M,) düz texel indeksi (UVRaster.texel_index).
    weights: görünüm başına (M,) ağırlık; ön kilit ve kulak baskınlığı uygulanmış olarak gelir.
    colors_of: bir görünümün gördüğü texel'lerin rengi. Tembel çağrılır, renkler bellekte birikmez.
    lock, lock_view: (M,) [0, 1] ön kilit maskesi ve ön görünümün indeksi. Verilirse artık dışındaki
        bantlarda kilit oranında yalnız bu görünüm kullanılır (görmediği texel'lerde kilit uygulanmaz).
    band_gain: görünüm başına en ince bantların çarpanı (detail.detail_gains; ayrıntı dengeleme). Dizinin
        boyu kadar seviyeye uygulanır, gerisi 1.
    Döner: texel rengi (M, 3) float32 [0, 255] ve kapsama (M,) bool (Σw > eşik). Görülmeyen texel'lerin
    rengi anlamsızdır; çağıran doldurur. Hata durumunda istisna fırlatır (bkz. blend_or_none).

    CUDA varsa ve `texture_gpu` açıksa aynı yöntem GPU'da çalışır (multiband_gpu.py); GPU hata verirse uyarıyla
    CPU'da yeniden yapılır.
    """
    n_views = len(weights)
    m = len(texel_index)
    if n_views == 0:
        raise ValueError("görünüm yok")
    wsum = np.zeros(m, np.float32)
    for w in weights:
        if w.shape != (m,):
            raise ValueError(f"ağırlık boyutu {w.shape}, beklenen ({m},)")
        wsum += w
    if not (wsum > WSUM_EPS).any():
        raise ValueError("hiçbir texel görülmüyor")
    del wsum
    from app.pipeline.texture.gpu import texture_device

    device = texture_device()
    if device is not None:
        from app.pipeline.texture.multiband_gpu import multiband_blend_torch

        n_levels = resolve_levels(size, levels)
        try:
            return multiband_blend_torch(
                texel_index,
                size,
                weights,
                colors_of,
                lock=lock,
                lock_view=lock_view,
                n_levels=n_levels,
                lock_count=lock_levels(n_levels),
                device=device,
                band_gain=band_gain,
            )
        except Exception:  # GPU belleği, sürücü: aynı sonuç CPU'da
            log.warning("çok bantlı harmanlama GPU'da yapılamadı; CPU'da yeniden", exc_info=True)
    return _multiband_blend_cpu(
        texel_index, size, weights, colors_of, lock=lock, lock_view=lock_view, levels=levels, band_gain=band_gain
    )


def _multiband_blend_cpu(
    texel_index: np.ndarray,
    size: int,
    weights: Sequence[np.ndarray],
    colors_of: ColorsOf,
    *,
    lock: np.ndarray | None = None,
    lock_view: int | None = None,
    levels: int | None = None,
    band_gain: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """multiband_blend'in CPU gövdesi (NumPy + OpenCV)."""
    import cv2

    n_views = len(weights)
    m = len(texel_index)
    wsum = np.zeros(m, np.float32)
    for w in weights:
        wsum += w
    covered = wsum > WSUM_EPS
    inv_wsum = np.zeros(m, np.float32)
    inv_wsum[covered] = 1.0 / wsum[covered]
    del wsum
    cov_idx = texel_index[covered]
    cov_map = np.zeros(size * size, bool)
    cov_map[cov_idx] = True
    cov_map = cov_map.reshape(size, size)

    n_levels = resolve_levels(size, levels)

    shapes = [(size, size)]
    for _ in range(n_levels):
        h, w_ = shapes[-1]
        shapes.append(((h + 1) // 2, (w_ + 1) // 2))
    acc = [np.zeros((h, w_, 3), np.float32) for h, w_ in shapes]

    lock_pyr: list[np.ndarray] = []
    if lock is not None and lock_view is not None and 0 <= lock_view < n_views and n_levels > 0:
        eff = np.clip(np.asarray(lock, np.float32), 0.0, 1.0) * (weights[lock_view] > 0)
        if eff.any():
            lmap = np.zeros(size * size, np.float32)
            lmap[texel_index] = eff
            lock_pyr.append(lmap.reshape(size, size))
            for _ in range(lock_levels(n_levels) - 1):
                lock_pyr.append(cv2.pyrDown(lock_pyr[-1]))

    for v in range(n_views):
        w = weights[v]
        seen = w > 0
        if not (seen & covered).any():
            continue  # Σ_v = 1 diğer görünümlerle zaten sağlanıyor; katkısı tam sıfır
        colors = np.asarray(colors_of(v, seen), np.float32)
        cmap = np.zeros((size * size, 3), np.float32)
        cmap[texel_index[seen]] = colors
        cmask = np.zeros(size * size, bool)
        cmask[texel_index[seen]] = True
        del colors
        g = _push_pull(cmap.reshape(size, size, 3), cmask.reshape(size, size))
        del cmap, cmask

        wn = np.zeros(size * size, np.float32)
        wn[cov_idx] = (w * inv_wsum)[covered]
        wmap = _push_pull(wn.reshape(size, size), cov_map)
        del wn

        for lvl in range(n_levels):
            g_next = cv2.pyrDown(g)
            band = cv2.pyrUp(g_next, dstsize=(g.shape[1], g.shape[0]))
            np.subtract(g, band, out=band)  # Laplacian bandı, yerinde
            del g
            if band_gain is not None and lvl < len(band_gain[v]) and band_gain[v][lvl] != 1.0:
                band *= np.float32(band_gain[v][lvl])  # ayrıntı dengeleme
            wl = wmap
            if lvl < len(lock_pyr):
                lk = lock_pyr[lvl]
                wl = (1.0 - lk) * wmap + (lk if v == lock_view else 0.0)
            band *= wl[..., None]
            acc[lvl] += band
            del band, wl
            g = g_next
            wmap = cv2.pyrDown(wmap)
        g *= wmap[..., None]
        acc[n_levels] += g
        del g, wmap

    out = acc[n_levels]
    for lvl in range(n_levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=(shapes[lvl][1], shapes[lvl][0]))
        out += acc[lvl]
        acc[lvl] = np.empty(0, np.float32)  # birikimi bırak
    if not np.isfinite(out).all():
        raise FloatingPointError("çok bantlı sonuçta sonlu olmayan değer")
    texel_color = np.clip(out.reshape(-1, 3)[texel_index], 0.0, 255.0).astype(np.float32)
    return texel_color, covered


def blend_or_none(
    texel_index: np.ndarray,
    size: int,
    weights: Sequence[np.ndarray],
    colors_of: ColorsOf,
    *,
    lock: np.ndarray | None = None,
    lock_view: int | None = None,
    levels: int | None = None,
    band_gain: Sequence[np.ndarray] | None = None,
) -> np.ndarray | None:
    """Akış asla çökmesin diye sarmalayıcı: hata olursa uyarı yazar ve None döner, çağıran v1'i kullanır."""
    t0 = time.perf_counter()
    try:
        texel_color, _ = multiband_blend(
            texel_index,
            size,
            weights,
            colors_of,
            lock=lock,
            lock_view=lock_view,
            levels=levels,
            band_gain=band_gain,
        )
    except Exception:  # bellek yetmezliği dahil her hata; v1 sonucu çağıranda zaten hazır
        log.warning("çok bantlı harmanlama başarısız; v1 ağırlıklı ortalama kullanılıyor", exc_info=True)
        return None
    log.info(
        "çok bantlı harmanlama: %d görünüm, %d seviye, %.2f sn",
        len(weights),
        resolve_levels(size, levels),
        time.perf_counter() - t0,
    )
    return texel_color


def blend_views(
    texel_index: np.ndarray,
    size: int,
    views: Sequence[tuple[Camera, np.ndarray]],
    weights: Sequence[np.ndarray],
    pixels: Sequence[np.ndarray],
    corrections: Mapping[str, ColorCorrection],
    front_lock: np.ndarray | None = None,
    v1: np.ndarray | None = None,
    detail_weights: Sequence[np.ndarray] | None = None,
) -> np.ndarray | None:
    """bake_texture'ın tek çağrısı. Döner: texel rengi (M, 3) ya da hata durumunda None (v1 kalır).

    views, weights, pixels aynı sıradadır: görünüm başına (kamera, görüntü), (M,) son ağırlık (kişi maskesi,
    ön kilit, kulak baskınlığı uygulanmış) ve (M, 2) piksel konumu. corrections: renk eşitleme düzeltmeleri
    (görünüm adına göre; eşitleme kapalıysa boş). front_lock verilirse ön görünüm kilit bölgesinde ince
    ayrıntının tek kaynağıdır. v1 verilirse dikiş ölçüsü (v1 → çok bantlı) günlüğe yazılır. detail_weights
    (baskınlık öncesi ağırlıklar) verilirse fotoğrafların ince bantları netliğe göre dengelenir (detail.py);
    dengeleme hata verirse atlanır.
    """
    from app.pipeline.texture.blending import apply_correction, sample

    front = next((i for i, (cam, _) in enumerate(views) if cam.view == "front"), None)

    def colors_of(i: int, seen: np.ndarray) -> np.ndarray:
        cam, image = views[i]
        colors = sample(image, pixels[i][seen])
        correction = corrections.get(cam.view)
        return apply_correction(colors, correction) if correction is not None else colors

    band_gain = None
    if detail_weights is not None:
        from app.pipeline.texture.detail import detail_gains

        try:
            lock = front_lock if front is not None else None
            band_gain = detail_gains(
                texel_index, size, views, detail_weights, colors_of, lock, resolve_levels(size, None)
            )
        except Exception:  # isteğe bağlı: dengelemesiz harmanlanır
            log.warning("ayrıntı dengeleme yapılamadı; atlanıyor", exc_info=True)
    blended = blend_or_none(
        texel_index,
        size,
        weights,
        colors_of,
        lock=front_lock if front is not None else None,
        lock_view=front,
        band_gain=band_gain,
    )
    if blended is not None and v1 is not None:
        log_seam(texel_index, size, weights, v1, blended)
    return blended


def log_seam(
    texel_index: np.ndarray, size: int, weights: Sequence[np.ndarray], v1: np.ndarray, blended: np.ndarray
) -> dict[str, dict[str, float]] | None:
    """Dikiş ölçüsünü (v1 → çok bantlı) günlüğe yazar ve döner. Ölçü hatası sonucu asla etkilemez."""
    try:
        label = texel_map(texel_index, size, dominant_view(weights), -1)
        change = weight_change(texel_index, size, weights)
        before = seam_jump(texel_map(texel_index, size, v1), label, change)
        after = seam_jump(texel_map(texel_index, size, blended), label, change)
    except Exception:  # yalnız ölçü; doku zaten hazır
        log.warning("dikiş ölçülemedi", exc_info=True)
        return None
    log.info(
        "dikiş (komşu texel RGB sıçraması, iç %.1f): baskın değişen %.1f → %.1f (%d çift), "
        "ani geçiş %.1f → %.1f (%d çift)",
        before["interior"],
        before["seam"],
        after["seam"],
        before["seam_pairs"],
        before.get("abrupt", 0.0),
        after.get("abrupt", 0.0),
        before.get("abrupt_pairs", 0),
    )
    return {"v1": before, "multiband": after}


# ---------------------------------------------------------------- dikiş ölçüsü (sayısal; görsele bakılmaz)


def dominant_view(weights: Sequence[np.ndarray]) -> np.ndarray:
    """(M,) en büyük ağırlıklı görünümün indeksi; hiçbir görünüm görmüyorsa −1."""
    m = len(weights[0]) if weights else 0
    best = np.full(m, -1, np.int16)
    best_w = np.zeros(m, np.float32)
    for i, w in enumerate(weights):
        better = w > best_w
        best[better] = i
        best_w[better] = w[better]
    return best


def texel_map(texel_index: np.ndarray, size: int, values: np.ndarray, fill: float = 0) -> np.ndarray:
    """(M, …) texel değerlerini (S, S, …) haritaya yayar; mesh dışı texel'ler fill alır."""
    out = np.full((size * size, *values.shape[1:]), fill, values.dtype)
    out[texel_index] = values
    return out.reshape(size, size, *values.shape[1:])


def weight_change(
    texel_index: np.ndarray, size: int, weights: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Komşu texel'ler arasında normalize ağırlık vektörünün değişimi (L1, 0–2).

    Döner: yatay (S, S−1) ve dikey (S−1, S) değişim. 1'e yakın değer, ağırlığın bir görünümden ötekine birden
    geçtiğini gösterir (örtülme kenarı, maske ya da kilit sınırı): v1'de dikişin asıl görüldüğü yerler.
    Bellek görünüm sayısından bağımsızdır.
    """
    m = len(texel_index)
    wsum = np.zeros(m, np.float32)
    for w in weights:
        wsum += w
    covered = wsum > WSUM_EPS
    inv = np.zeros(m, np.float32)
    inv[covered] = 1.0 / wsum[covered]
    h = np.zeros((size, size - 1), np.float32)
    v = np.zeros((size - 1, size), np.float32)
    for w in weights:
        norm = np.zeros(size * size, np.float32)
        norm[texel_index] = w * inv
        norm = norm.reshape(size, size)
        h += np.abs(np.diff(norm, axis=1))
        v += np.abs(np.diff(norm, axis=0))
    return h, v


def seam_jump(
    texture: np.ndarray,
    label: np.ndarray,
    change: tuple[np.ndarray, np.ndarray] | None = None,
    abrupt: float = 0.5,
) -> dict[str, float]:
    """Komşu texel çiftlerinde ortalama renk sıçraması (RGB uzaklığı, 0–255 ölçeğinde).

    texture (S, S, 3); label (S, S) baskın görünüm, −1 = görülmeyen; change: weight_change çıktısı.
    seam: baskın görünümün değiştiği çiftler. abrupt: bunlardan ağırlığın birden değiştiği (L1 > abrupt) çiftler.
    interior: aynı görünüme ait çiftler (dokunun doğal gradyanı). Oran 1'e ne kadar yakınsa dikiş o kadar
    görünmezdir.
    """
    sums = {"seam": 0.0, "abrupt": 0.0, "interior": 0.0}
    counts = {"seam": 0, "abrupt": 0, "interior": 0}
    pairs = (
        (texture[:, :-1], texture[:, 1:], label[:, :-1], label[:, 1:], change[0] if change else None),
        (texture[:-1], texture[1:], label[:-1], label[1:], change[1] if change else None),
    )
    for a, b, la, lb, ch in pairs:
        valid = (la >= 0) & (lb >= 0)
        jump = np.linalg.norm(a.astype(np.float32) - b.astype(np.float32), axis=-1)
        groups = {"seam": valid & (la != lb), "interior": valid & (la == lb)}
        if ch is not None:
            groups["abrupt"] = groups["seam"] & (ch > abrupt)
        for key, sel in groups.items():
            sums[key] += float(jump[sel].sum())
            counts[key] += int(sel.sum())
    mean = {k: (sums[k] / counts[k] if counts[k] else 0.0) for k in sums}
    interior = mean["interior"]
    out = {
        "seam": round(mean["seam"], 3),
        "interior": round(interior, 3),
        "ratio": round(mean["seam"] / interior, 3) if interior > 0 else 0.0,
        "seam_pairs": counts["seam"],
    }
    if change is not None:
        out["abrupt"] = round(mean["abrupt"], 3)
        out["abrupt_ratio"] = round(mean["abrupt"] / interior, 3) if interior > 0 else 0.0
        out["abrupt_pairs"] = counts["abrupt"]
    return out


# ---------------------------------------------------------------- yardımcı


def _push_pull(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    """blending.push_pull ile aynı yöntem, kanal sayısından bağımsız: values (S, S) ya da (S, S, C).

    Bilinen texel'ler aynen kalır; boşlar kaba ölçekteki ortalamalarla dolar. Bilinen maske sabitken
    değerlere göre doğrusaldır (ağırlıkların toplamı 1 ise doldurulmuşların toplamı da her yerde 1).
    """
    import cv2

    tail = values.shape[2:]
    expand = (1,) * len(tail)
    known_e = known.reshape(known.shape + expand)
    # Kaba seviyeler: toplam renk ve bilinen texel sayısı. Sayılar tam sayı olduğundan her texel ya
    # ortalamasını alır (sayı ≥ 1) ya da kaba seviyeden gelir (sayı 0): blending.push_pull'daki alfa ile aynı.
    levels: list[tuple[np.ndarray, np.ndarray]] = []
    c = np.where(known_e, values, 0.0).astype(np.float32, copy=False)
    k = known.astype(np.float32)
    while min(k.shape) > 1:
        h, w = (k.shape[0] // 2) * 2, (k.shape[1] // 2) * 2
        c = c[:h, :w].reshape(h // 2, 2, w // 2, 2, *tail).sum(axis=(1, 3))
        k = k[:h, :w].reshape(h // 2, 2, w // 2, 2).sum(axis=(1, 3))
        levels.append((c, k))
    c_top, k_top = levels.pop() if levels else (c, k)
    filled = c_top / np.maximum(k_top.reshape(k_top.shape + expand), 1e-6)
    for c_l, k_l in reversed(levels):
        up = cv2.resize(filled, (k_l.shape[1], k_l.shape[0]), interpolation=cv2.INTER_LINEAR).reshape(
            c_l.shape
        )
        kk = k_l.reshape(k_l.shape + expand)
        np.divide(c_l, kk, out=up, where=kk > 0)
        filled = up
    # Tam çözünürlük: bilinen texel'ler aynen, boşlar kaba seviyeden (geçici kopya yok)
    out = cv2.resize(filled, (known.shape[1], known.shape[0]), interpolation=cv2.INTER_LINEAR)
    out = out.reshape(values.shape).astype(np.float32, copy=False)
    np.copyto(out, values, where=known_e)
    return out
