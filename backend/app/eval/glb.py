"""İş çıktısını okur: model.glb + metadata.json → FLAME topolojisinde mesh ve doku. Sahip: Eren.

Yazan taraf app/pipeline/export.py'dir. Akışın GLB'si tek "head" düğümü taşır: UV dikişlerinde vertex'ler
çoğalır, metadata.vertex_map her GLB vertex'ini FLAME vertex'ine bağlar. Yüz sırası FLAME'le aynıdır
(texture/uv_raster.py → atlas_from_uv_layout). Okuyucu genel glTF 2.0 ikili dosyasını izler (byteStride dahil),
ama düğüm dönüşümü taşıyan dosyaları reddeder: akış dönüşüm yazmaz.
"""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942
_COMPONENT = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
FLAME_TOPOLOGY = "FLAME2023"


class ModelError(ValueError):
    """İş çıktısı okunamadı ya da ölçüme uygun değil (Türkçe ileti)."""


@dataclass
class GlbMesh:
    vertices: np.ndarray  # (N, 3) float64, metre, kanonik çerçeve
    faces: np.ndarray  # (F, 3) int64, GLB vertex indeksleri
    uvs: np.ndarray  # (N, 2) float64, glTF kuralı: (0, 0) dokunun sol üst köşesi
    texture: np.ndarray | None  # (H, W, 3) uint8 sRGB


@dataclass
class EvalModel:
    """Ölçülecek model: FLAME vertex'leri (kaynak topoloji) ve çizim için GLB mesh'i."""

    glb: GlbMesh
    vertex_map: np.ndarray  # (N,) GLB vertex → FLAME vertex
    flame_vertices: np.ndarray  # (V, 3) float64; V = metadata.flame_vertex_count
    flame_faces: np.ndarray  # (F, 3) int64; GLB yüzleriyle aynı sıra
    metadata: dict[str, Any]

    @property
    def warning_codes(self) -> list[str]:
        return [str(w.get("code")) for w in self.metadata.get("warnings", []) if isinstance(w, dict)]


def read_glb(source: Path | bytes) -> GlbMesh:
    data = source.read_bytes() if isinstance(source, Path) else source
    if len(data) < 20:
        raise ModelError("GLB dosyası çok kısa")
    magic, version, _total = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ModelError("GLB 2.0 dosyası değil")
    gltf: dict[str, Any] | None = None
    binary = b""
    offset = 12
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8 : offset + 8 + length]
        offset += 8 + length
        if kind == _CHUNK_JSON:
            gltf = json.loads(chunk)
        elif kind == _CHUNK_BIN and not binary:
            binary = chunk
    if gltf is None:
        raise ModelError("GLB'de JSON bölümü yok")

    def accessor(index: int) -> np.ndarray:
        acc = gltf["accessors"][index]
        view = gltf["bufferViews"][acc["bufferView"]]
        dtype = np.dtype(_COMPONENT[acc["componentType"]])
        width = _WIDTH[acc["type"]]
        start = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        stride = int(view.get("byteStride") or dtype.itemsize * width)
        arr = np.ndarray(
            (int(acc["count"]), width), dtype, buffer=binary, offset=start, strides=(stride, dtype.itemsize)
        )
        return arr.copy()

    nodes = gltf.get("nodes", [])
    node = next((n for n in nodes if n.get("name") == "head" and "mesh" in n), None)
    node = node or next((n for n in nodes if "mesh" in n), None)
    if node is None:
        raise ModelError("GLB'de mesh düğümü yok")
    if any(key in node for key in ("matrix", "rotation", "scale", "translation")):
        raise ModelError("düğüm dönüşümü taşıyan GLB desteklenmiyor (akış dönüşüm yazmaz)")
    prim = gltf["meshes"][node["mesh"]]["primitives"][0]
    attrs = prim["attributes"]
    if "POSITION" not in attrs or "TEXCOORD_0" not in attrs or "indices" not in prim:
        raise ModelError("GLB mesh'inde konum, UV ya da indeks yok")
    vertices = accessor(attrs["POSITION"]).astype(np.float64)
    uvs = accessor(attrs["TEXCOORD_0"]).astype(np.float64)
    faces = accessor(prim["indices"]).reshape(-1, 3).astype(np.int64)
    return GlbMesh(vertices, faces, uvs, _base_color_texture(gltf, prim, binary))


def _base_color_texture(gltf: dict[str, Any], prim: dict[str, Any], binary: bytes) -> np.ndarray | None:
    from PIL import Image

    try:
        material = gltf["materials"][prim["material"]]
        tex_index = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        image = gltf["images"][gltf["textures"][tex_index]["source"]]
        view = gltf["bufferViews"][image["bufferView"]]
    except (KeyError, IndexError, TypeError):
        return None
    start = int(view.get("byteOffset", 0))
    with Image.open(io.BytesIO(binary[start : start + int(view["byteLength"])])) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_model(model_dir: Path) -> EvalModel:
    """model.glb + metadata.json. FLAME topolojisi değilse (yer tutucu kafa) ModelError."""
    glb_path, meta_path = model_dir / "model.glb", model_dir / "metadata.json"
    if not glb_path.is_file() or not meta_path.is_file():
        raise ModelError("klasörde model.glb ya da metadata.json yok")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("topology") != FLAME_TOPOLOGY:
        raise ModelError(f"model FLAME değil (topoloji: {metadata.get('topology')}); kişiye özgü değil")
    glb = read_glb(glb_path)
    vertex_map = np.asarray(metadata.get("vertex_map") or [], dtype=np.int64)
    n_flame = int(metadata.get("flame_vertex_count") or 0)
    if len(vertex_map) != len(glb.vertices) or n_flame <= 0 or vertex_map.max(initial=-1) >= n_flame:
        raise ModelError("metadata.vertex_map GLB ile uyuşmuyor")
    flame_vertices = np.full((n_flame, 3), np.nan)
    flame_vertices[vertex_map] = glb.vertices
    return EvalModel(glb, vertex_map, flame_vertices, vertex_map[glb.faces], metadata)
