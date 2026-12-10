"""Dışa aktarma. Sahip: Eren.

    write_glb(path, mesh, texture_jpeg)       dokulu GLB 2.0; saf numpy (trimesh gerekmez → son yedek de bu)
    write_zip(path, mesh, texture_jpeg, glb)  export.zip: model.glb + model.obj + model.mtl + texture.png
    write_metadata(path, metadata)            metadata.json (alanlar: docs/api.md)

Çerçeve: glTF ile kanonik çerçevemiz aynı (+Y yukarı, +Z ileri, sağ el); eksen dönüşümü yok.
UV: glTF kuralı, (0, 0) = görüntünün SOL ÜST köşesi. OBJ'ye yazarken v ters çevrilir.
"""

import io
import json
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_GLB_MAGIC = b"glTF"
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942
PNG_COMPRESS_LEVEL = 1  # export.zip'teki texture.png (write_zip)
_FLOAT, _UINT = 5126, 5125
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963


@dataclass
class MeshData:
    vertices: np.ndarray  # (N, 3) metre, kanonik çerçeve
    faces: np.ndarray  # (F, 3) dışa bakan CCW
    uvs: np.ndarray  # (N, 2) glTF kuralı
    vertex_map: np.ndarray  # (N,) GLB vertex → FLAME vertex (UV dikişinde çoğalan vertex'ler için)
    normals: np.ndarray | None = None  # verilmezse hesaplanır


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = vertices.astype(np.float64)
    f = faces.astype(np.int64)
    face_n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # alanla ağırlıklı
    normals = np.zeros_like(v)
    for k in range(3):
        np.add.at(normals, f[:, k], face_n)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return (normals / np.maximum(length, 1e-12)).astype(np.float32)


def _pad4(data: bytes, fill: bytes) -> bytes:
    return data + fill * (-len(data) % 4)


def glb_bytes(mesh: MeshData, texture_jpeg: bytes) -> bytes:
    positions = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    normals = mesh.normals if mesh.normals is not None else vertex_normals(mesh.vertices, mesh.faces)
    normals = np.ascontiguousarray(normals, dtype=np.float32)
    uvs = np.ascontiguousarray(mesh.uvs, dtype=np.float32)
    indices = np.ascontiguousarray(mesh.faces, dtype=np.uint32).reshape(-1)

    blobs = [positions.tobytes(), normals.tobytes(), uvs.tobytes(), indices.tobytes(), texture_jpeg]
    targets = [_ARRAY_BUFFER, _ARRAY_BUFFER, _ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER, None]
    buffer_views: list[dict[str, Any]] = []
    binary = b""
    for blob, target in zip(blobs, targets, strict=True):
        view: dict[str, Any] = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(blob)}
        if target is not None:
            view["target"] = target
        buffer_views.append(view)
        binary += _pad4(blob, b"\x00")

    n = len(positions)
    gltf = {
        "asset": {"version": "2.0", "generator": "burun3d"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "head"}],
        "meshes": [
            {
                "name": "head",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "skin",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.9,
                },
            }
        ],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": 4, "mimeType": "image/jpeg"}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": _FLOAT,
                "count": n,
                "type": "VEC3",
                "min": positions.min(axis=0).tolist(),
                "max": positions.max(axis=0).tolist(),
            },
            {"bufferView": 1, "componentType": _FLOAT, "count": n, "type": "VEC3"},
            {"bufferView": 2, "componentType": _FLOAT, "count": n, "type": "VEC2"},
            {"bufferView": 3, "componentType": _UINT, "count": len(indices), "type": "SCALAR"},
        ],
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(binary)}],
    }
    json_chunk = _pad4(json.dumps(gltf, separators=(",", ":")).encode(), b" ")
    total = 12 + 8 + len(json_chunk) + 8 + len(binary)
    return b"".join(
        [
            _GLB_MAGIC,
            struct.pack("<II", 2, total),
            struct.pack("<II", len(json_chunk), _CHUNK_JSON),
            json_chunk,
            struct.pack("<II", len(binary), _CHUNK_BIN),
            binary,
        ]
    )


def write_glb(path: Path, mesh: MeshData, texture_jpeg: bytes) -> bytes:
    data = glb_bytes(mesh, texture_jpeg)
    path.write_bytes(data)
    return data


def _obj_text(mesh: MeshData) -> str:
    normals = mesh.normals if mesh.normals is not None else vertex_normals(mesh.vertices, mesh.faces)
    lines = ["# Burun 3D: metre, +Y yukarı, +Z ileri", "mtllib model.mtl", "usemtl skin"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in mesh.vertices]
    lines += [f"vt {u:.6f} {1.0 - v:.6f}" for u, v in mesh.uvs]
    lines += [f"vn {x:.5f} {y:.5f} {z:.5f}" for x, y, z in normals]
    lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in (mesh.faces + 1)]
    return "\n".join(lines) + "\n"


def write_zip(path: Path, mesh: MeshData, texture_jpeg: bytes, glb: bytes) -> None:
    from PIL import Image

    png = io.BytesIO()
    # PNG kayıpsızdır, sıkıştırma düzeyi yalnız dosya boyutunu değiştirir. 4096² atlasta düzey 1 ~0,5 sn ve
    # ~10 MB; varsayılan (6) ~1,6 sn ve ~8 MB (10 Aralık).
    Image.open(io.BytesIO(texture_jpeg)).save(png, format="PNG", compress_level=PNG_COMPRESS_LEVEL)
    mtl = "newmtl skin\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd texture.png\n"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # GLB (JPEG dokulu) ve PNG zaten sıkıştırılmış: deflate yalnız süre harcar
        zf.writestr("model.glb", glb, compress_type=zipfile.ZIP_STORED)
        zf.writestr("model.obj", _obj_text(mesh))
        zf.writestr("model.mtl", mtl)
        zf.writestr("texture.png", png.getvalue(), compress_type=zipfile.ZIP_STORED)


def write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.write_text(json.dumps(metadata, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
