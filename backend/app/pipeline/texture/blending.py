"""Renk örnekleme, harmanlama ve dolgu. Sahip: Eren.

v1: ağırlıklı ortalama. TODO(Eren, v2): renk eşitleme + Laplacian piramidi (çok bantlı, dikişsiz).
Dolgu: push-pull; görülmeyen bölgeler ve UV adalarının çevresi (padding) komşu renklerle dolar.
"""

import numpy as np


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


def to_jpeg(texture: np.ndarray, quality: int = 90) -> bytes:
    import cv2

    rgb = np.clip(texture, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG kodlanamadı")
    return buf.tobytes()
