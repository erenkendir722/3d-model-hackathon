"""scripts/demo_timing.py: süre ölçüm betiği. Yüz verisi KULLANMAZ: sentetik gradyan görüntüler."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.config import get_settings

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "demo_timing.py"
_spec = importlib.util.spec_from_file_location("demo_timing", SCRIPT)
assert _spec is not None and _spec.loader is not None
demo_timing = importlib.util.module_from_spec(_spec)
sys.modules["demo_timing"] = demo_timing  # dataclass'lar modülü sys.modules'ta arar
_spec.loader.exec_module(demo_timing)


def _write_jpeg(path: Path, w: int, h: int, orientation: int | None = None) -> None:
    x = np.linspace(0, 255, w, dtype=np.uint8)
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    Image.fromarray(np.stack([np.tile(x, (h, 1))] * 3, axis=-1)).save(path, format="JPEG", exif=exif)


@pytest.fixture
def inputs_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "kisi"
    folder.mkdir()
    for slot in ("front", "right45", "left45"):
        _write_jpeg(folder / f"{slot}.jpg", 600, 800)
    (folder / "notlar.txt").write_text("yok sayılır")
    return folder


@pytest.fixture(autouse=True)
def _settings(tmp_path, monkeypatch):
    monkeypatch.setenv("BURUN_DATA_DIR", str(tmp_path / "runtime"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_find_inputs_requires_three_photos(tmp_path: Path) -> None:
    folder = tmp_path / "eksik"
    folder.mkdir()
    _write_jpeg(folder / "front.jpg", 100, 100)
    with pytest.raises(demo_timing.InputError, match="right45, left45"):
        demo_timing.find_inputs(folder)


def test_browser_upload_matches_frontend_rule(tmp_path: Path) -> None:
    big = tmp_path / "front.jpg"
    _write_jpeg(big, 3600, 4800, orientation=6)  # telefon: 90° döndürülmüş, 4096'dan büyük
    up = demo_timing.browser_upload("front", big, downscale=True)
    assert (up.width, up.height) == (4096, 3072)  # yön uygulandı, uzun kenar 4096
    assert (up.orig_width, up.orig_height) == (3600, 4800)
    with Image.open(io.BytesIO(up.data)) as img:
        assert img.size == (4096, 3072)
        assert img.getexif().get(0x0112) == 1

    # 12 MP'lik telefon fotoğrafı (4032 px) ve küçükler olduğu gibi gider: doku tam çözünürlükten örnekler
    for slot, (w, h) in (("left45", (3024, 4032)), ("right45", (600, 800))):
        path = tmp_path / f"{slot}.jpg"
        _write_jpeg(path, w, h)
        assert demo_timing.browser_upload(slot, path, downscale=True).data == path.read_bytes()


def test_server_mode_only_accepts_local_addresses() -> None:
    assert demo_timing._check_local("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    assert demo_timing._check_local("http://localhost:8000") == "http://localhost:8000"
    for url in ("http://example.com:8000", "https://abc.trycloudflare.com", "ftp://localhost"):
        with pytest.raises(demo_timing.InputError):
            demo_timing._check_local(url)


def test_inprocess_run_reports_numbers_and_cleans_up(inputs_dir: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "olcum.json"
    code = demo_timing.main([str(inputs_dir), "--runs", "1", "--texture-size", "512", "--json", str(out)])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["summary"]["done"] == 1
    assert report["summary"]["total_max_s"] < demo_timing.LIMIT_S
    assert set(report["runs"][0]["timings"]) == set(demo_timing.STAGES)
    assert report["runs"][0]["glb_mb"] > 0
    printed = capsys.readouterr().out
    assert "kisi" not in printed and str(inputs_dir) not in printed  # klasör yolu / kişi adı çıktıda yok
    assert not list((tmp_path / "runtime").glob("*/outputs/model.glb"))


def test_inprocess_run_without_pipeline_packages(inputs_dir: Path, monkeypatch) -> None:
    """Temel kurulum (make setup-backend): doku yedeği devreye girer, betik yine sayı üretir."""
    for name in ("xatlas", "open3d", "cv2"):
        monkeypatch.setitem(sys.modules, name, None)
    assert demo_timing.main([str(inputs_dir), "--runs", "1", "--texture-size", "512"]) == 0
