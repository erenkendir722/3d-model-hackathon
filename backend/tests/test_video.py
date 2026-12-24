"""Videodan kare seçimi: netlik, renk sırası, telefon döndürmesi. Sentetik video, yüz verisi yok."""

import io
import struct
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

cv2 = pytest.importorskip("cv2")

from app.config import get_settings
from app.main import create_app
from app.pipeline.io import UnsupportedFileError, extract_video_frames, video_rotation

W, H, N = 1920, 1080, 48


def _frame(i: int) -> np.ndarray:
    """Dama tahtası; sol üst çeyrek kırmızı. Her 3 karenin 2'si bulanık."""
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.repeat((((yy // 40 + xx // 40) % 2) * 255).astype(np.uint8)[..., None], 3, axis=2)
    img[: H // 2, : W // 2] = (0, 0, 255)  # BGR kırmızı
    return img if i % 3 == 0 else cv2.GaussianBlur(img, (31, 31), 12)


@pytest.fixture(scope="module")
def video(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    assert writer.isOpened()
    for i in range(N):
        writer.write(_frame(i))
    writer.release()
    return path


def _with_rotation(src: Path, dst: Path, degrees_cw: int) -> Path:
    """Telefon videosu taklidi: 'tkhd' döndürme matrisini yazar."""
    data = bytearray(src.read_bytes())
    i = data.find(b"tkhd") + 4
    offset = i + (52 if data[i] == 1 else 40)
    one, minus = 0x10000, -0x10000 & 0xFFFFFFFF
    a, b, c, d = {90: (0, one, minus, 0), 180: (minus, 0, 0, minus), 270: (0, minus, one, 0)}[degrees_cw]
    struct.pack_into(">9I", data, offset, a, b, 0, c, d, 0, 0, 0, 0x40000000)
    dst.write_bytes(data)
    return dst


def _red_quadrant(rgb: np.ndarray) -> str:
    h, w = rgb.shape[:2]
    quads = {
        "sol-üst": rgb[: h // 2, : w // 2],
        "sağ-üst": rgb[: h // 2, w // 2 :],
        "sol-alt": rgb[h // 2 :, : w // 2],
        "sağ-alt": rgb[h // 2 :, w // 2 :],
    }
    return max(quads, key=lambda k: quads[k][..., 0].mean() - quads[k][..., 2].mean())


def test_picks_sharpest_frame_per_slice(video: Path) -> None:
    frames = extract_video_frames(video, max_frames=6)
    assert len(frames) == 6
    assert all(f.index % 3 == 0 for f in frames)  # bulanık kareler elendi
    assert [f.t for f in frames] == sorted(f.t for f in frames)


def test_resized_and_rgb(video: Path) -> None:
    frame = extract_video_frames(video, max_frames=2)[0]
    assert frame.rgb.shape == (720, 1280, 3)
    assert _red_quadrant(frame.rgb) == "sol-üst"  # BGR → RGB doğru


def test_phone_rotation_applied(video: Path, tmp_path: Path) -> None:
    assert video_rotation(video) == 0
    rotated = _with_rotation(video, tmp_path / "portrait.mp4", 90)
    assert video_rotation(rotated) == 90
    frame = extract_video_frames(rotated, max_frames=2)[0]
    assert frame.rgb.shape == (1280, 720, 3)  # dikey
    assert _red_quadrant(frame.rgb) == "sağ-üst"  # 90° saat yönü (oynatıcılarla aynı)
    assert video_rotation(_with_rotation(video, tmp_path / "r270.mp4", 270)) == 270


def test_unreadable_video(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"video degil")
    assert video_rotation(bad) == 0
    with pytest.raises(UnsupportedFileError):
        extract_video_frames(bad)


def test_deadline_cuts_end_of_video(video: Path) -> None:
    """Kesme dolunca çözme durur: dilimler videonun tamamına dağıtıldığı için sondaki dilimler boş kalır."""
    frames = extract_video_frames(video, max_frames=6, deadline_s=0.0)
    assert [f.index for f in frames] == [0]


def test_stage_io_uses_video_settings(video: Path, monkeypatch) -> None:
    from app.pipeline import orchestrator

    seen: dict = {}

    def fake_extract(path: Path, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(orchestrator, "extract_video_frames", fake_extract)
    monkeypatch.setenv("BURUN_VIDEO_MAX_FRAMES", "7")
    monkeypatch.setenv("BURUN_VIDEO_DEADLINE_S", "0")
    monkeypatch.setenv("BURUN_SCAN_ROOT", "/yok")  # makinedeki gerçek taramalar okunmasın
    get_settings.cache_clear()
    try:
        orchestrator._stage_io(orchestrator.Context(inputs=orchestrator.JobInputs(photos={}, video=video)))
    finally:
        get_settings.cache_clear()
    assert seen == {"max_frames": 7, "deadline_s": 1.0}  # bozuk kesme değeri alt sınıra çekilir


def test_reconstruct_with_video(video: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BURUN_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BURUN_TEXTURE_SIZE", "512")
    get_settings.cache_clear()
    buf = io.BytesIO()
    Image.fromarray(np.full((400, 300, 3), 128, np.uint8)).save(buf, format="JPEG")
    files = {s: (f"{s}.jpg", buf.getvalue(), "image/jpeg") for s in ("front", "right45", "left45")}
    files["video"] = ("clip.mp4", video.read_bytes(), "video/mp4")
    with TestClient(create_app()) as client:
        job_id = client.post("/api/reconstruct", files=files).json()["job_id"]
        deadline = time.monotonic() + 15
        while (job := client.get(f"/api/jobs/{job_id}").json())["status"] not in {"done", "error"}:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert job["status"] == "done", job
        meta = client.get(f"/api/jobs/{job_id}/metadata.json").json()
        # oturtma bağlanana kadar video karelerinin kamerası yok → rozet 0 (dürüst sayım)
        assert meta["inputs_used"]["video_frames"] == 0
    get_settings.cache_clear()
