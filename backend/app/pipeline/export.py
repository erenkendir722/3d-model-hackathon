"""Dışa aktarma. Sahip: Eren.

    write_glb(path, mesh, texture_jpeg, hair)       dokulu GLB 2.0; saf numpy (trimesh gerekmez → son yedek de bu)
    write_zip(path, mesh, texture_jpeg, glb, hair)  export.zip: model.glb + model.obj + model.mtl + texture.png
                                                    (+ hair.obj + hair.mtl + hair_texture.jpg; dokusuz saçta hair.ply)
    write_metadata(path, metadata)                  metadata.json (alanlar: docs/api.md)

Düğümler (docs/api.md): `head` FLAME kafası (dokulu, vertex_map geçerli, düzenlenen) ve isteğe bağlı `hair` (Faz 2.8,
taramanın saç katmanı: dokulu, kenarı saydamlaşan; dokusu yapılamadıysa vertex renkli; düzenlenmez). Ölçüm ve arayüz
kafayı adıyla bulur.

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
_FLOAT, _UINT, _UBYTE = 5126, 5125, 5121
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963


@dataclass
class MeshData:
    vertices: np.ndarray  # (N, 3) metre, kanonik çerçeve
    faces: np.ndarray  # (F, 3) dışa bakan CCW
    uvs: np.ndarray  # (N, 2) glTF kuralı
    vertex_map: np.ndarray  # (N,) GLB vertex → FLAME vertex (UV dikişinde çoğalan vertex'ler için)
    normals: np.ndarray | None = None  # verilmezse hesaplanır


@dataclass
class HairData:
    """GLB'nin `hair` düğümü. Dokusu varsa dokulu ve saydam kenarlı, yoksa vertex renkli ve opak."""

    vertices: np.ndarray  # (N, 3) metre, kanonik çerçeve
    faces: np.ndarray  # (F, 3) dışa bakan CCW
    colors: np.ndarray  # (N, 3) uint8 sRGB; yalnız dokusuz saçta kullanılır
    uvs: np.ndarray | None = None  # (N, 2) glTF kuralı
    alpha: np.ndarray | None = None  # (N,) [0, 1]; None: opak
    texture_jpeg: bytes | None = None

    @property
    def textured(self) -> bool:
        return self.texture_jpeg is not None and self.uvs is not None

    def solid_faces(self) -> np.ndarray:
        """Saydamlığı taşıyamayan biçim (OBJ) için: saç çizgisinin dışındaki saydam şerit kesilmiş üçgenler."""
        if self.alpha is None:
            return self.faces
        return self.faces[(self.alpha[self.faces] >= 0.5).all(axis=1)]


def srgb_to_linear(colors: np.ndarray) -> np.ndarray:
    """(N, 3) uint8 sRGB → [0, 1] doğrusal (glTF COLOR_0 doğrusaldır)."""
    c = np.asarray(colors, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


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


def _append_hair(gltf: dict[str, Any], hair: HairData, blobs: list[tuple[bytes, int | None]]) -> None:
    """`hair` düğümünü ekler: glTF'ye düğüm, mesh, malzeme ve erişimciler; blobs'a tamponlar.

    Dokulu saç iki primitive'dir: opak üçgenler ve yalnız saydamlaşan kenar (COLOR_0'ın alfası, alphaMode BLEND).
    Hepsi BLEND olsaydı derinliğe yazmayan görüntüleyiciler (glTF'nin önerisi) saçın öte yanını berisinin üstüne
    çizerdi."""
    accessors: list[dict[str, Any]] = gltf["accessors"]
    m = len(hair.vertices)

    def buffer(data: np.ndarray, target: int | None) -> int:
        blobs.append((data.tobytes(), target))
        return len(blobs) - 1

    def accessor(view: int, kind: str, component: int, count: int, **extra: Any) -> int:
        accessors.append(
            {"bufferView": view, "componentType": component, "count": count, "type": kind, **extra}
        )
        return len(accessors) - 1

    pos = np.ascontiguousarray(hair.vertices, dtype=np.float32)
    attributes = {
        "POSITION": accessor(
            buffer(pos, _ARRAY_BUFFER), "VEC3", _FLOAT, m,
            min=pos.min(axis=0).tolist(), max=pos.max(axis=0).tolist(),
        ),
        "NORMAL": accessor(
            buffer(vertex_normals(hair.vertices, hair.faces), _ARRAY_BUFFER), "VEC3", _FLOAT, m
        ),
    }  # fmt: skip
    pbr: dict[str, Any] = {
        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.9,
    }
    primitives: list[dict[str, Any]] = []

    def primitive(faces: np.ndarray, attrs: dict[str, int], name: str, **material: Any) -> None:
        if not len(faces):
            return
        index = buffer(np.ascontiguousarray(faces, dtype=np.uint32), _ELEMENT_ARRAY_BUFFER)
        # çift yüzlü: katman açık yüzey, kenarından içi görünür
        gltf["materials"].append({"name": name, "pbrMetallicRoughness": pbr, "doubleSided": True, **material})
        primitives.append(
            {
                "attributes": attrs,
                "indices": accessor(index, "SCALAR", _UINT, 3 * len(faces)),
                "material": len(gltf["materials"]) - 1,
            }
        )

    if hair.textured:
        assert hair.uvs is not None and hair.texture_jpeg is not None
        uv = np.ascontiguousarray(hair.uvs, dtype=np.float32)
        attributes["TEXCOORD_0"] = accessor(buffer(uv, _ARRAY_BUFFER), "VEC2", _FLOAT, m)
        blobs.append((hair.texture_jpeg, None))
        gltf["images"].append({"bufferView": len(blobs) - 1, "mimeType": "image/jpeg"})
        gltf["textures"].append({"sampler": 0, "source": len(gltf["images"]) - 1})
        pbr["baseColorTexture"] = {"index": len(gltf["textures"]) - 1}
        alpha = np.ones(m) if hair.alpha is None else np.clip(hair.alpha, 0.0, 1.0)
        fades = (alpha[hair.faces] < 1.0).any(axis=1)
        primitive(hair.faces[~fades], dict(attributes), "hair")
        if fades.any():
            rgba = np.full((m, 4), 255, np.uint8)  # renk dokudan; COLOR_0 yalnız saydamlığı taşır
            rgba[:, 3] = np.round(255.0 * alpha)
            edge = accessor(buffer(rgba, _ARRAY_BUFFER), "VEC4", _UBYTE, m, normalized=True)
            primitive(hair.faces[fades], attributes | {"COLOR_0": edge}, "hair_edge", alphaMode="BLEND")
    else:
        color = np.ascontiguousarray(srgb_to_linear(hair.colors), dtype=np.float32)
        attributes["COLOR_0"] = accessor(buffer(color, _ARRAY_BUFFER), "VEC3", _FLOAT, m)
        primitive(hair.faces, attributes, "hair")
    gltf["meshes"].append({"name": "hair", "primitives": primitives})
    gltf["nodes"].append({"mesh": len(gltf["meshes"]) - 1, "name": "hair"})
    gltf["scenes"][0]["nodes"].append(len(gltf["nodes"]) - 1)


def glb_bytes(mesh: MeshData, texture_jpeg: bytes, hair: HairData | None = None) -> bytes:
    """Kafa düğümünün tamponları (bufferView 0–4) saç olsa da aynı yerde: arayüz düzenlenen konumları yerinde yazar."""
    positions = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    normals = mesh.normals if mesh.normals is not None else vertex_normals(mesh.vertices, mesh.faces)
    normals = np.ascontiguousarray(normals, dtype=np.float32)
    uvs = np.ascontiguousarray(mesh.uvs, dtype=np.float32)
    indices = np.ascontiguousarray(mesh.faces, dtype=np.uint32).reshape(-1)

    blobs: list[tuple[bytes, int | None]] = [
        (positions.tobytes(), _ARRAY_BUFFER),
        (normals.tobytes(), _ARRAY_BUFFER),
        (uvs.tobytes(), _ARRAY_BUFFER),
        (indices.tobytes(), _ELEMENT_ARRAY_BUFFER),
        (texture_jpeg, None),
    ]
    n = len(positions)
    gltf: dict[str, Any] = {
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
    }
    if hair is not None and len(hair.faces) > 0 and len(hair.vertices) > 0:
        _append_hair(gltf, hair, blobs)
    views: list[dict[str, Any]] = []
    binary = b""
    for blob, target in blobs:
        view: dict[str, Any] = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(blob)}
        if target is not None:
            view["target"] = target
        views.append(view)
        binary += _pad4(blob, b"\x00")
    gltf |= {"bufferViews": views, "buffers": [{"byteLength": len(binary)}]}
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


def write_glb(path: Path, mesh: MeshData, texture_jpeg: bytes, hair: HairData | None = None) -> bytes:
    data = glb_bytes(mesh, texture_jpeg, hair)
    path.write_bytes(data)
    return data


def _obj_text(mesh: MeshData, mtl: str = "model.mtl", material: str = "skin") -> str:
    normals = mesh.normals if mesh.normals is not None else vertex_normals(mesh.vertices, mesh.faces)
    lines = ["# Burun 3D: metre, +Y yukarı, +Z ileri", f"mtllib {mtl}", f"usemtl {material}"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in mesh.vertices]
    lines += [f"vt {u:.6f} {1.0 - v:.6f}" for u, v in mesh.uvs]
    lines += [f"vn {x:.5f} {y:.5f} {z:.5f}" for x, y, z in normals]
    lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in (mesh.faces + 1)]
    return "\n".join(lines) + "\n"


def _mtl_text(material: str, texture: str) -> str:
    return f"newmtl {material}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd {texture}\n"


def hair_obj(hair: HairData) -> str:
    """Dokulu saç, OBJ (hair.mtl, hair_texture.jpg). OBJ'de vertex saydamlığı yok: saydam kenar kesilir."""
    assert hair.uvs is not None
    faces = hair.solid_faces()
    used, local = np.unique(faces, return_inverse=True)
    normals = vertex_normals(hair.vertices, hair.faces)  # kesilmemiş katmandan: kenarda ışık kırılmaz
    mesh = MeshData(hair.vertices[used], local.reshape(-1, 3), hair.uvs[used], used, normals[used])
    return _obj_text(mesh, "hair.mtl", "hair")


def hair_ply(hair: HairData) -> bytes:
    """Dokusuz saç, ikili PLY (vertex rengi sRGB uchar): OBJ'de standart vertex rengi yok."""
    v = np.asarray(hair.vertices, np.float32)
    f = np.asarray(hair.faces, np.int64)
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment Burun 3D: metre, +Y yukari, +Z ileri\n"
        f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")  # PLY başlığı ASCII
    vert = np.zeros(len(v), [("p", "<f4", 3), ("c", "u1", 3)])
    vert["p"], vert["c"] = v, np.asarray(hair.colors, np.uint8)
    face = np.zeros(len(f), [("n", "u1"), ("i", "<i4", 3)])
    face["n"], face["i"] = 3, f
    return header + vert.tobytes() + face.tobytes()


def write_zip(
    path: Path, mesh: MeshData, texture_jpeg: bytes, glb: bytes, hair: HairData | None = None
) -> None:
    from PIL import Image

    png = io.BytesIO()
    # PNG kayıpsızdır, sıkıştırma düzeyi yalnız dosya boyutunu değiştirir. 4096² atlasta düzey 1 ~0,5 sn ve
    # ~10 MB; varsayılan (6) ~1,6 sn ve ~8 MB (10 Aralık).
    Image.open(io.BytesIO(texture_jpeg)).save(png, format="PNG", compress_level=PNG_COMPRESS_LEVEL)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # GLB (JPEG dokulu) ve PNG zaten sıkıştırılmış: deflate yalnız süre harcar
        zf.writestr("model.glb", glb, compress_type=zipfile.ZIP_STORED)
        zf.writestr("model.obj", _obj_text(mesh))
        zf.writestr("model.mtl", _mtl_text("skin", "texture.png"))
        zf.writestr("texture.png", png.getvalue(), compress_type=zipfile.ZIP_STORED)
        if hair is None or not len(hair.faces):
            return
        if not hair.textured:
            zf.writestr("hair.ply", hair_ply(hair))
            return
        assert hair.texture_jpeg is not None
        zf.writestr("hair.obj", hair_obj(hair))
        zf.writestr("hair.mtl", _mtl_text("hair", "hair_texture.jpg"))
        zf.writestr("hair_texture.jpg", hair.texture_jpeg, compress_type=zipfile.ZIP_STORED)


def write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.write_text(json.dumps(metadata, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
