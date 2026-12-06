"""GET /api/jobs/{id}/photos/{slot}.jpg: bindirme için işlenmiş fotoğraf. Yüz verisi KULLANMAZ: sentetik gradyan."""

import io
import time
from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import get_settings
from app.main import create_app
from app.pipeline.io import load_image


def _jpeg(w: int, h: int, exif_orientation: int | None = None) -> bytes:
    """Yatay gradyan; 90° ile 270° döndürme birbirinden ayırt edilir."""
    x = np.linspace(0, 255, w, dtype=np.uint8)
    img = Image.fromarray(np.stack([np.tile(x, (h, 1))] * 3, axis=-1))
    buf = io.BytesIO()
    exif = Image.Exif()
    if exif_orientation:
        exif[0x0112] = exif_orientation
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch) -> Iterator[TestClient]:
    monkeypatch.setenv("BURUN_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BURUN_TEXTURE_SIZE", "512")  # testte hız için
    get_settings.cache_clear()
    with TestClient(create_app()) as c:
        yield c
    get_settings.cache_clear()


def _wait_done(client: TestClient, job_id: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/api/jobs/{job_id}").json()
        if body["status"] in {"done", "error"}:
            return body
        time.sleep(0.05)
    raise AssertionError("iş zamanında bitmedi")


def test_photo_is_fitting_image(client: TestClient) -> None:
    uploads = {
        "front": _jpeg(2400, 1800, exif_orientation=6),  # döndürülür (1800×2400), sonra 1200×1600'e küçülür
        "right45": _jpeg(800, 1000),
        "left45": _jpeg(1000, 800),
    }
    files = {slot: (f"{slot}.jpg", data, "image/jpeg") for slot, data in uploads.items()}
    job_id = client.post("/api/reconstruct", files=files).json()["job_id"]
    assert _wait_done(client, job_id)["status"] == "done"
    meta = client.get(f"/api/jobs/{job_id}/metadata.json").json()
    cameras = {c["view"]: c for c in meta["cameras"]}
    assert "front" in cameras

    for slot, data in uploads.items():
        response = client.get(f"/api/jobs/{job_id}/photos/{slot}.jpg")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert response.headers["cache-control"] == "no-store"
        served = np.asarray(Image.open(io.BytesIO(response.content)).convert("RGB"), dtype=np.int16)
        expected = load_image(data).rgb.astype(np.int16)  # akışın oturttuğu görüntü
        assert served.shape == expected.shape
        assert np.abs(served - expected).mean() < 2.0  # yalnız JPEG kaybı; yön ve ölçek aynı
        if slot in cameras:
            assert (served.shape[1], served.shape[0]) == (cameras[slot]["width"], cameras[slot]["height"])
    assert (cameras["front"]["width"], cameras["front"]["height"]) == (1200, 1600)

    assert client.get(f"/api/jobs/{job_id}/photos/right90.jpg").status_code == 404  # yüklenmedi
    assert client.get(f"/api/jobs/{job_id}/photos/top.jpg").status_code == 422  # bilinmeyen alan

    assert client.delete(f"/api/jobs/{job_id}").status_code == 204
    assert client.get(f"/api/jobs/{job_id}/photos/front.jpg").status_code == 404


def test_photo_unknown_job(client: TestClient) -> None:
    assert client.get("/api/jobs/deadbeef/photos/front.jpg").status_code == 404
