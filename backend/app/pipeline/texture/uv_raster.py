"""UV atlası ve UV raster (bir kerelik ön hesap). Sahip: Eren.

Mesh'ten bağımsızdır: yer tutucu kafada da FLAME'de de aynı kod çalışır.
UV kuralı glTF: (0, 0) = görüntünün SOL ÜST köşesi; raster satırı i ↔ v = (i + 0.5) / S.
FLAME'in kendi UV'si (OBJ, sol alt köşe) kullanılırsa yüklerken v → 1 - v çevrilmeli.
"""

from dataclasses import dataclass, field
from pathlib import Path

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


def atlas_from_uv_layout(
    faces: np.ndarray, uv_coords: np.ndarray, uv_faces: np.ndarray, *, flip_v: bool = True
) -> UVAtlas:
    """Hazır UV düzeninden atlas (örn. FLAME şablon OBJ'si); xatlas'a gerek yok.

    Her (vertex, uv) çifti bir atlas vertex'i olur: UV dikişindeki vertex'ler çoğalır, vmapping bunları
    kaynak vertex'e bağlar. Yüz sırası kaynakla aynı kalır. OBJ'de (0, 0) sol alt köşedir; glTF için
    flip_v=True ile v → 1 - v çevrilir.
    """
    faces = np.asarray(faces, dtype=np.int64)
    uv_faces = np.asarray(uv_faces, dtype=np.int64)
    if faces.shape != uv_faces.shape or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"yüz ve UV yüzü uyuşmuyor: {faces.shape} / {uv_faces.shape}")
    pairs = np.stack([faces.ravel(), uv_faces.ravel()], axis=1)
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    uvs = np.asarray(uv_coords, dtype=np.float32)[unique[:, 1]].copy()
    if flip_v:
        uvs[:, 1] = 1.0 - uvs[:, 1]
    return UVAtlas(vmapping=unique[:, 0], faces=inverse.reshape(-1, 3), uvs=uvs)


def read_obj_uv_layout(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OBJ'den (yüzler, vt koordinatları, yüz UV indeksleri); 0 tabanlı. Çokgenler yelpaze ile üçgenlenir.

    Vertex konumları okunmaz: geometri oturtmadan gelir, OBJ yalnız UV düzeni için kullanılır.
    """
    uv_coords: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []
    uv_faces: list[tuple[int, int, int]] = []
    n_vertices = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            n_vertices += 1
        elif parts[0] == "vt":
            uv_coords.append((float(parts[1]), float(parts[2])))
        elif parts[0] == "f":
            corners = []
            for token in parts[1:]:
                fields = token.split("/")
                if len(fields) < 2 or not fields[1]:
                    raise ValueError("OBJ yüzünde UV indeksi yok (f v/vt bekleniyor)")
                v, vt = int(fields[0]), int(fields[1])  # negatif = sondan say (OBJ kuralı)
                corners.append(
                    (v - 1 if v > 0 else n_vertices + v, vt - 1 if vt > 0 else len(uv_coords) + vt)
                )
            for k in range(1, len(corners) - 1):
                tri = (corners[0], corners[k], corners[k + 1])
                faces.append(tuple(c[0] for c in tri))  # type: ignore[arg-type]
                uv_faces.append(tuple(c[1] for c in tri))  # type: ignore[arg-type]
    if not faces or not uv_coords:
        raise ValueError("OBJ'de UV'li yüz bulunamadı")
    return (
        np.asarray(faces, dtype=np.int64),
        np.asarray(uv_coords, dtype=np.float32),
        np.asarray(uv_faces, dtype=np.int64),
    )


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
