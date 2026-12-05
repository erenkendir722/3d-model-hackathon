"""UV atlası ve UV raster (bir kerelik ön hesap). Sahip: Eren.

Mesh'ten bağımsızdır: yer tutucu kafada da FLAME'de de aynı kod çalışır.
UV kuralı glTF: (0, 0) = görüntünün SOL ÜST köşesi; raster satırı i ↔ v = (i + 0.5) / S.
FLAME'in kendi UV'si (OBJ, sol alt köşe) kullanılırsa yüklerken v → 1 - v çevrilmeli.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class UVAtlas:
    vmapping: np.ndarray  # (N',) atlas vertex'i → kaynak vertex (metadata.vertex_map)
    faces: np.ndarray  # (F, 3) atlas vertex indeksleri; kaynak yüzlerle AYNI sırada
    uvs: np.ndarray  # (N', 2) glTF kuralı
    _rasters: dict[int, "UVRaster"] = field(default_factory=dict, repr=False)

    def raster(self, size: int) -> "UVRaster":
        if size not in self._rasters:
            self._rasters[size] = rasterize(self.uvs[self.faces], size)
        return self._rasters[size]


@dataclass
class UVRaster:
    size: int
    texel_index: np.ndarray  # (M,) düz texel indeksi (satır * S + sütun), yalnız mesh'e düşen texel'ler
    tri_id: np.ndarray  # (M,) kaynak yüz indeksi
    bary: np.ndarray  # (M, 3) float32


def build_atlas(vertices: np.ndarray, faces: np.ndarray) -> UVAtlas:
    """xatlas ile UV açılımı. FLAME için açılışta bir kez çalışır (~0,4 sn)."""
    import xatlas

    vmapping, indices, uvs = xatlas.parametrize(vertices.astype(np.float32), faces.astype(np.uint32))
    return UVAtlas(vmapping=vmapping.astype(np.int64), faces=indices.astype(np.int64), uvs=uvs)


def rasterize(face_uvs: np.ndarray, size: int) -> UVRaster:
    """Her texel merkezi için hangi üçgene düştüğünü ve barycentric ağırlıklarını bulur."""
    import cv2

    pix = face_uvs.astype(np.float64) * size - 0.5  # texel merkezleri tam sayıya düşer
    ids = np.full((size, size), -1, np.int32)
    fixed = np.round(pix * 16).astype(np.int32)  # shift=4: 1/16 piksel hassasiyet
    for k in range(len(fixed)):
        cv2.fillPoly(ids, [fixed[k]], int(k), lineType=cv2.LINE_8, shift=4)

    texel_index = np.flatnonzero(ids.ravel() >= 0)
    tri = ids.ravel()[texel_index].astype(np.int64)
    rows, cols = np.divmod(texel_index, size)
    p = np.stack([cols, rows], axis=1).astype(np.float64)
    a, b, c = pix[tri, 0], pix[tri, 1], pix[tri, 2]
    v0, v1, v2 = b - a, c - a, p - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denom = d00 * d11 - d01 * d01
    denom[np.abs(denom) < 1e-12] = 1e-12  # dejenere UV üçgeni
    w1 = (d11 * d20 - d01 * d21) / denom
    w2 = (d00 * d21 - d01 * d20) / denom
    bary = np.clip(np.stack([1 - w1 - w2, w1, w2], axis=1), 0, 1)  # kenar texel'leri hafif taşar
    bary /= np.maximum(bary.sum(axis=1, keepdims=True), 1e-12)
    return UVRaster(size=size, texel_index=texel_index, tri_id=tri, bary=bary.astype(np.float32))
