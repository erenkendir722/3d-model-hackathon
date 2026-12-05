"""HEIC (iPhone varsayılanı) okuma. Örnek dosya macOS 'sips' ile sentetik görüntüden üretilir; yüz verisi yok."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.pipeline.io import is_readable_image, load_image

pytest.importorskip("pi_heif")
pytestmark = pytest.mark.skipif(
    shutil.which("sips") is None, reason="HEIC örneği yalnız macOS'ta üretilebiliyor"
)


def test_heic_is_read(tmp_path: Path) -> None:
    rgb = np.zeros((1500, 2000, 3), np.uint8)
    rgb[:750, :1000] = (255, 0, 0)
    Image.fromarray(rgb).save(tmp_path / "src.jpg", quality=92)
    heic = tmp_path / "photo.heic"
    subprocess.run(
        ["sips", "-s", "format", "heic", str(tmp_path / "src.jpg"), "--out", str(heic)],
        check=True,
        capture_output=True,
    )
    assert is_readable_image(heic.read_bytes())
    loaded = load_image(heic)
    assert loaded.rgb.shape == (1200, 1600, 3)
    assert loaded.rgb[:600, :800, 0].mean() > 200  # kırmızı çeyrek yerinde
