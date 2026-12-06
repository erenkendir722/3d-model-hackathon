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
from collections.abc import Callable, Sequence

import numpy as np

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
) -> tuple[np.ndarray, np.ndarray]:
    """Çok bantlı harmanlama.

    texel_index: (M,) düz texel indeksi (UVRaster.texel_index).
    weights: görünüm başına (M,) ağırlık; ön kilit ve kulak baskınlığı uygulanmış olarak gelir.
    colors_of: bir görünümün gördüğü texel'lerin rengi. Tembel çağrılır, renkler bellekte birikmez.
    lock, lock_view: (M,) [0, 1] ön kilit maskesi ve ön görünümün indeksi. Verilirse artık dışındaki
        bantlarda kilit oranında yalnız bu görünüm kullanılır (görmediği texel'lerde kilit uygulanmaz).
    Döner: texel rengi (M, 3) float32 [0, 255] ve kapsama (M,) bool (Σw > eşik). Görülmeyen texel'lerin
    rengi anlamsızdır; çağıran doldurur. Hata durumunda istisna fırlatır (bkz. blend_or_none).
    """
    import cv2

    n_views = len(weights)
    m = len(texel_index)
    if n_views == 0:
        raise ValueError("görünüm yok")
    wsum = np.zeros(m, np.float32)
    for w in weights:
        if w.shape != (m,):
            raise ValueError(f"ağırlık boyutu {w.shape}, beklenen ({m},)")
        wsum += w
    covered = wsum > WSUM_EPS
    if not covered.any():
        raise ValueError("hiçbir texel görülmüyor")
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
) -> np.ndarray | None:
    """Akış asla çökmesin diye sarmalayıcı: hata olursa uyarı yazar ve None döner, çağıran v1'i kullanır."""
    t0 = time.perf_counter()
    try:
        texel_color, _ = multiband_blend(
            texel_index, size, weights, colors_of, lock=lock, lock_view=lock_view, levels=levels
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


def seam_jump(texture: np.ndarray, label: np.ndarray) -> dict[str, float]:
    """Komşu texel çiftlerinde ortalama renk sıçraması (RGB uzaklığı, 0–255 ölçeğinde).

    texture (S, S, 3); label (S, S) baskın görünüm, −1 = görülmeyen.
    seam: baskın görünümün değiştiği çiftler. interior: aynı görünüme ait çiftler (dokunun doğal gradyanı).
    seam / interior oranı 1'e ne kadar yakınsa dikiş o kadar görünmezdir.
    """
    seam_sum = interior_sum = 0.0
    seam_n = interior_n = 0
    pairs = (
        (texture[:, :-1], texture[:, 1:], label[:, :-1], label[:, 1:]),
        (texture[:-1], texture[1:], label[:-1], label[1:]),
    )
    for a, b, la, lb in pairs:
        valid = (la >= 0) & (lb >= 0)
        jump = np.linalg.norm(a.astype(np.float32) - b.astype(np.float32), axis=-1)
        seam = valid & (la != lb)
        same = valid & (la == lb)
        seam_sum += float(jump[seam].sum())
        seam_n += int(seam.sum())
        interior_sum += float(jump[same].sum())
        interior_n += int(same.sum())
    seam_mean = seam_sum / seam_n if seam_n else 0.0
    interior_mean = interior_sum / interior_n if interior_n else 0.0
    return {
        "seam": round(seam_mean, 3),
        "interior": round(interior_mean, 3),
        "ratio": round(seam_mean / interior_mean, 3) if interior_mean > 0 else 0.0,
        "seam_pairs": seam_n,
    }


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
