"""Çok bantlı harmanlamanın torch/CUDA sürümü. Sahip: Eren.

`multiband.multiband_blend` ile aynı yöntem ve aynı sonuç (yuvarlama farkı içinde):
- Gauss piramidi OpenCV `pyrDown`/`pyrUp` gibi: çekirdek [1 4 6 4 1] / 16, kenar yansıtma 101.
- push-pull: 2×2 toplam ve çift doğrusal büyütme (OpenCV INTER_LINEAR'ın yarım piksel kuralı).
- Konvolüsyonlar cuDNN yerine kaydırmalı toplamla yazılır: belirlenimci, aynı girdi aynı dokuyu verir.

Neden: 4096² atlas ve 12 görünümde (5 fotoğraf + 7 video karesi) harmanlama CPU'da ~16 sn sürüyordu; dokunun en
büyük kalemiydi (10 Aralık). Hata olursa çağıran (multiband.multiband_blend) CPU yoluna döner.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

WSUM_EPS = 1e-6  # multiband.WSUM_EPS ile aynı


def _reflect_pad2(x: torch.Tensor, axis: int) -> torch.Tensor:
    """Eksen boyunca 2'şer texel yansıtma 101 dolgusu: "cb|abcdefgh|gf"."""
    import torch

    n = x.shape[axis]
    left = x.narrow(axis, 1, 2).flip(axis)
    right = x.narrow(axis, n - 3, 2).flip(axis)
    return torch.cat([left, x, right], dim=axis)


def _filter5(xp: torch.Tensor, axis: int) -> torch.Tensor:
    """2 texel dolgulu girdide [1 4 6 4 1] / 16 süzgeci."""
    n = xp.shape[axis] - 4
    s = [xp.narrow(axis, k, n) for k in range(5)]
    return (s[0] + s[4] + 4.0 * (s[1] + s[3]) + 6.0 * s[2]) * (1.0 / 16.0)


def pyr_down(x: torch.Tensor) -> torch.Tensor:
    """(C, H, W) → (C, ⌈H/2⌉, ⌈W/2⌉): OpenCV pyrDown."""
    y = _filter5(_reflect_pad2(x, 2), 2)
    y = _filter5(_reflect_pad2(y, 1), 1)
    return y[:, ::2, ::2]


def _up_axis(x: torch.Tensor, axis: int, out_len: int) -> torch.Tensor:
    """Bir eksende OpenCV pyrUp: çift çıktılar (x[k-1] + 6 x[k] + x[k+1]) / 8, tekler (x[k] + x[k+1]) / 2.
    Kenarlar yansıtma 101 (x[-1] = x[1]); sağ uçta x[n] = x[n-1]."""
    import torch

    n = x.shape[axis]
    prev = torch.cat([x.narrow(axis, 1, 1), x.narrow(axis, 0, n - 1)], dim=axis)
    nxt = torch.cat([x.narrow(axis, 1, n - 1), x.narrow(axis, n - 1, 1)], dim=axis)
    even = (prev + 6.0 * x + nxt) * 0.125
    odd = (x + nxt) * 0.5
    stacked = torch.stack([even, odd], dim=axis + 1)
    shape = list(x.shape)
    shape[axis] = 2 * n
    return stacked.reshape(shape).narrow(axis, 0, out_len)


def pyr_up(x: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    """(C, h, w) → (C, H, W): OpenCV pyrUp (dstsize ile)."""
    return _up_axis(_up_axis(x, 1, out_hw[0]), 2, out_hw[1])


def _resize_bilinear(x: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    """(C, h, w) → (C, H, W): OpenCV resize INTER_LINEAR (yarım piksel kuralı)."""
    import torch.nn.functional as F

    return F.interpolate(x[None], size=out_hw, mode="bilinear", align_corners=False)[0]


def push_pull(values: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """multiband._push_pull'un torch karşılığı. values (C, H, W), known (H, W) bool."""
    import torch

    kf = known.to(values.dtype)
    c = values * kf
    k = kf[None]
    levels: list[tuple[torch.Tensor, torch.Tensor]] = []
    while min(k.shape[1:]) > 1:
        h, w = (k.shape[1] // 2) * 2, (k.shape[2] // 2) * 2
        c = c[:, :h, :w].reshape(c.shape[0], h // 2, 2, w // 2, 2).sum(dim=(2, 4))
        k = k[:, :h, :w].reshape(1, h // 2, 2, w // 2, 2).sum(dim=(2, 4))
        levels.append((c, k))
    c_top, k_top = levels.pop() if levels else (c, k)
    filled = c_top / k_top.clamp(min=1e-6)
    for c_l, k_l in reversed(levels):
        up = _resize_bilinear(filled, (k_l.shape[1], k_l.shape[2]))
        filled = torch.where(k_l > 0, c_l / k_l.clamp(min=1e-6), up)
    out = _resize_bilinear(filled, (known.shape[0], known.shape[1]))
    return torch.where(known[None], values, out)


def band_magnitudes_torch(
    texel_index: np.ndarray, size: int, luma: np.ndarray, known: np.ndarray, levels: int, device: Any
) -> list[np.ndarray]:
    """detail._band_magnitudes_cpu'nun torch karşılığı: texel başına |Laplacian bandı|, en ince `levels` seviye."""
    import torch

    with torch.no_grad():
        ti = torch.as_tensor(np.asarray(texel_index, np.int64), device=device)
        kn_t = torch.as_tensor(np.asarray(known, bool), device=device)
        idx = ti[kn_t]
        vals = torch.zeros(size * size, dtype=torch.float32, device=device)
        vals[idx] = torch.as_tensor(np.asarray(luma, np.float32), device=device)[kn_t]
        kmap = torch.zeros(size * size, dtype=torch.bool, device=device)
        kmap[idx] = True
        g = push_pull(vals.reshape(1, size, size), kmap.reshape(size, size))
        r, c = ti // size, ti % size
        out = []
        for lvl in range(levels):
            g_next = pyr_down(g)
            band = g - pyr_up(g_next, (g.shape[1], g.shape[2]))
            rl = torch.clamp(r >> lvl, max=band.shape[1] - 1)
            cl = torch.clamp(c >> lvl, max=band.shape[2] - 1)
            out.append(band[0, rl, cl].abs().cpu().numpy())
            g = g_next
        return out


def multiband_blend_torch(
    texel_index: np.ndarray,
    size: int,
    weights: Sequence[np.ndarray],
    colors_of: Callable[[int, np.ndarray], np.ndarray],
    *,
    lock: np.ndarray | None,
    lock_view: int | None,
    n_levels: int,
    lock_count: int,
    device: Any,
    band_gain: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """multiband.multiband_blend'in GPU gövdesi; girdi denetimi ve seviye sayısı çağırandan gelir."""
    import torch

    m = len(texel_index)
    wsum = np.zeros(m, np.float32)
    for w in weights:
        wsum += w
    covered = wsum > WSUM_EPS
    inv_wsum = np.zeros(m, np.float32)
    inv_wsum[covered] = 1.0 / wsum[covered]
    del wsum

    with torch.no_grad():
        ti = torch.as_tensor(np.asarray(texel_index, np.int64), device=device)
        cov_t = torch.as_tensor(covered, device=device)
        cov_idx = ti[cov_t]
        flat_n = size * size
        cov_map = torch.zeros(flat_n, dtype=torch.bool, device=device)
        cov_map[cov_idx] = True
        cov_map = cov_map.reshape(size, size)

        shapes = [(size, size)]
        for _ in range(n_levels):
            h, w_ = shapes[-1]
            shapes.append(((h + 1) // 2, (w_ + 1) // 2))
        acc = [torch.zeros((3, h, w_), dtype=torch.float32, device=device) for h, w_ in shapes]

        lock_pyr: list[torch.Tensor] = []
        if lock is not None and lock_view is not None and 0 <= lock_view < len(weights) and n_levels > 0:
            eff = np.clip(np.asarray(lock, np.float32), 0.0, 1.0) * (weights[lock_view] > 0)
            if eff.any():
                lmap = torch.zeros(flat_n, dtype=torch.float32, device=device)
                lmap[ti] = torch.as_tensor(eff, device=device)
                lock_pyr.append(lmap.reshape(1, size, size))
                for _ in range(lock_count - 1):
                    lock_pyr.append(pyr_down(lock_pyr[-1]))

        for v, w in enumerate(weights):
            seen = w > 0
            if not (seen & covered).any():
                continue
            colors = np.asarray(colors_of(v, seen), np.float32)
            idx = ti[torch.as_tensor(seen, device=device)]
            cmap = torch.zeros((flat_n, 3), dtype=torch.float32, device=device)
            cmap[idx] = torch.as_tensor(colors, device=device)
            cmask = torch.zeros(flat_n, dtype=torch.bool, device=device)
            cmask[idx] = True
            del colors
            g = push_pull(cmap.reshape(size, size, 3).permute(2, 0, 1), cmask.reshape(size, size))
            del cmap, cmask

            wn = torch.zeros(flat_n, dtype=torch.float32, device=device)
            wn[cov_idx] = torch.as_tensor((w * inv_wsum)[covered], device=device)
            wmap = push_pull(wn.reshape(1, size, size), cov_map)
            del wn

            for lvl in range(n_levels):
                g_next = pyr_down(g)
                band = g - pyr_up(g_next, (g.shape[1], g.shape[2]))
                if band_gain is not None and lvl < len(band_gain[v]) and band_gain[v][lvl] != 1.0:
                    band = band * float(band_gain[v][lvl])  # ayrıntı dengeleme
                wl = wmap
                if lvl < len(lock_pyr):
                    lk = lock_pyr[lvl]
                    wl = (1.0 - lk) * wmap + (lk if v == lock_view else 0.0)
                acc[lvl] += band * wl
                del band, wl
                g = g_next
                wmap = pyr_down(wmap)
            acc[n_levels] += g * wmap
            del g, wmap

        out = acc[n_levels]
        for lvl in range(n_levels - 1, -1, -1):
            out = pyr_up(out, shapes[lvl]) + acc[lvl]
            acc[lvl] = torch.empty(0, device=device)
        if not bool(torch.isfinite(out).all()):
            raise FloatingPointError("çok bantlı sonuçta sonlu olmayan değer")
        texel_color = out.permute(1, 2, 0).reshape(-1, 3)[ti].clamp(0.0, 255.0)
        return texel_color.cpu().numpy().astype(np.float32), covered
