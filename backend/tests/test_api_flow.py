"""Uçtan uca API akışı (yer tutucu kafayla). Yüz verisi KULLANMAZ: sentetik gradyan görüntüler."""

import io
import json
import struct
import time
import zipfile
from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import get_settings
from app.main import create_app
from app.pipeline.io import load_image

try:  # temel kurulumda (make setup-backend) doku pişirme yok; akış ön izdüşüm yedeğiyle çalışır
    import open3d  # noqa: F401
    import xatlas  # noqa: F401

    _HAS_PIPELINE = True
except ImportError:
    _HAS_PIPELINE = False


def _jpeg(w: int = 800, h: int = 1000, exif_orientation: int | None = None) -> bytes:
    x = np.linspace(0, 255, w, dtype=np.uint8)
    rgb = np.stack([np.tile(x, (h, 1))] * 3, axis=-1)
    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    if exif_orientation:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        img.save(buf, format="JPEG", exif=exif)
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch) -> Iterator[TestClient]:
    monkeypatch.setenv("BURUN_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BURUN_TEXTURE_SIZE", "512")  # testte hız için
    get_settings.cache_clear()
    with TestClient(create_app()) as c:
        yield c
    get_settings.cache_clear()


def _photos(*slots: str) -> dict[str, tuple[str, bytes, str]]:
    return {slot: (f"{slot}.jpg", _jpeg(), "image/jpeg") for slot in slots}


def _wait_done(client: TestClient, job_id: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/api/jobs/{job_id}").json()
        if body["status"] in {"done", "error"}:
            return body
        time.sleep(0.05)
    raise AssertionError("iş zamanında bitmedi")


def _parse_glb(data: bytes) -> tuple[dict, bytes]:
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    assert (magic, version, total) == (b"glTF", 2, len(data))
    json_len, json_type = struct.unpack_from("<II", data, 12)
    assert json_type == 0x4E4F534A and json_len % 4 == 0
    gltf = json.loads(data[20 : 20 + json_len])
    bin_len, bin_type = struct.unpack_from("<II", data, 20 + json_len)
    assert bin_type == 0x004E4942
    return gltf, data[28 + json_len : 28 + json_len + bin_len]


def test_full_flow(client: TestClient) -> None:
    response = client.post("/api/reconstruct", files=_photos("front", "right45", "left45", "right90"))
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    job = _wait_done(client, job_id)
    assert job["status"] == "done", job
    assert job["progress"] == 1.0
    assert {"io", "texture", "export", "total"} <= set(job["timings"])

    glb = client.get(f"/api/jobs/{job_id}/model.glb")
    assert glb.status_code == 200
    assert glb.headers["content-type"] == "model/gltf-binary"
    gltf, binary = _parse_glb(glb.content)
    n_vertices = gltf["accessors"][0]["count"]

    meta = client.get(f"/api/jobs/{job_id}/metadata.json").json()

    # Yüzler dışa bakmalı (glTF ön yüz = CCW). Ölçüt işaretli hacim: sarım ters dönerse negatif olur.
    # "normal · merkez > 0" oranı yalnız dışbükey yer tutucu elipsoitte ~1'dir. FLAME kafası dışbükey değildir
    # (göz küresinin arkası, burun delikleri, kulak kıvrımları); orada çoğunluk yeter (FLAME'li makinede ~0,8).
    view = gltf["bufferViews"]
    pos = np.frombuffer(binary, np.float32, n_vertices * 3, view[0]["byteOffset"]).reshape(-1, 3)
    idx = np.frombuffer(binary, np.uint32, gltf["accessors"][3]["count"], view[3]["byteOffset"]).reshape(
        -1, 3
    )
    tri = pos[idx].astype(np.float64)
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    volume_cm3 = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6 * 1e6
    outward = float((np.einsum("ij,ij->i", face_n, tri.mean(axis=1)) > 0).mean())
    detail = (
        f"topoloji {meta['topology']}, işaretli hacim {volume_cm3:.0f} cm³, dışa bakan oran {outward:.3f}"
    )
    print(detail)
    assert volume_cm3 > 0, detail
    assert outward > (0.99 if meta["topology"] == "PLACEHOLDER" else 0.5), detail

    assert meta["units"] == "m" and meta["frame"] == {"up": "+Y", "forward": "+Z", "left": "+X"}
    assert len(meta["vertex_map"]) == n_vertices
    if _HAS_PIPELINE:
        # UV atlası dikişlerde vertex çoğaltır; çoğaltma yoksa doku pişirme yedeğe düşmüş demektir
        assert meta["flame_vertex_count"] < len(meta["vertex_map"])
    assert meta["inputs_used"]["right90"] is True and meta["inputs_used"]["left90"] is False
    assert meta["cameras"][0]["view"] == "front"
    assert set(meta["pivot"]) == {"nasion", "pronasale", "subnasale"}

    archive = zipfile.ZipFile(io.BytesIO(client.get(f"/api/jobs/{job_id}/export.zip").content))
    assert set(archive.namelist()) == {"model.glb", "model.obj", "model.mtl", "texture.png"}

    assert client.delete(f"/api/jobs/{job_id}").status_code == 204
    assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_missing_required_photo(client: TestClient) -> None:
    response = client.post("/api/reconstruct", files=_photos("front", "right45"))
    assert response.status_code == 400
    assert response.json()["issues"][0]["code"] == "MISSING_PHOTO"


def test_unreadable_required_photo(client: TestClient) -> None:
    files = _photos("front", "right45")
    files["left45"] = ("left45.jpg", b"bu bir resim degil", "image/jpeg")
    response = client.post("/api/reconstruct", files=files)
    assert response.status_code == 400
    assert response.json()["issues"][0]["code"] == "UNSUPPORTED_FILE"


def test_bad_job_id(client: TestClient) -> None:
    assert client.get("/api/jobs/../../etc").status_code == 404
    assert client.get("/api/jobs/zzzzzzzz").status_code == 422
    assert client.get("/api/jobs/00000000").status_code == 404


def test_validate(client: TestClient) -> None:
    ok = client.post(
        "/api/validate", files={"file": ("a.jpg", _jpeg(), "image/jpeg")}, data={"slot": "left45"}
    )
    assert ok.status_code == 200 and ok.json()["detected_view"] == "left45"
    bad = client.post("/api/validate", files={"file": ("a.jpg", b"xx", "image/jpeg")})
    assert bad.json()["issues"][0]["code"] == "UNSUPPORTED_FILE"


def test_load_image_exif_and_resize() -> None:
    loaded = load_image(_jpeg(w=2400, h=1800, exif_orientation=6))  # 90° döndürülmüş çekim
    h, w = loaded.rgb.shape[:2]
    assert (w, h) == (1200, 1600)  # dikey hâle geldi, uzun kenar 1600
    assert loaded.original_size == (1800, 2400)
