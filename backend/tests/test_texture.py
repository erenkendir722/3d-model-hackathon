"""Doku pişirme: yön kuralları ve kapsama. Sentetik renkli görüntüler, yüz verisi yok.

Kurallar (docs/conventions.md): +X kişinin solu; yaw + = kamera kişinin sağında; ön görüntünün
solu kişinin sağıdır. Bu test bunlardan biri bozulursa (ayna doku) kırmızıya döner.
"""

import io

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("open3d")
pytest.importorskip("xatlas")

from app.pipeline.orchestrator import _ellipsoid_head, _placeholder_atlas
from app.pipeline.texture import bake_texture
from app.pipeline.texture.blending import push_pull
from app.pipeline.texture.projection import Camera

RED, GREEN, BLUE, YELLOW = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)


def _camera(view: str, az_deg: float, d: float = 0.5, w: int = 600, h: int = 800) -> Camera:
    az = np.radians(az_deg)
    center = np.array([-np.sin(az) * d, 0.0, np.cos(az) * d])
    fwd = -center / np.linalg.norm(center)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(fwd, right), fwd])
    K = np.array([[950.0, 0, w / 2], [0, 950.0, h / 2], [0, 0, 1]])
    return Camera(view, K, R, -R @ center, w, h)


def _image(left: tuple[int, int, int], right: tuple[int, int, int], w: int = 600, h: int = 800) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2], img[:, w // 2 :] = left, right
    return img


@pytest.fixture(scope="module")
def baked() -> tuple[np.ndarray, np.ndarray]:
    verts, faces = _ellipsoid_head()
    atlas = _placeholder_atlas()
    views = [
        (_camera("front", 0), _image(RED, BLUE)),
        (_camera("right45", 45), _image(GREEN, GREEN)),
        (_camera("left45", -45), _image(YELLOW, YELLOW)),
    ]
    result = bake_texture(verts, faces, atlas, views, size=512)
    assert set(result.coverage) == {"front", "right45", "left45"}
    assert 0.1 < result.unseen < 0.6  # ense görülmez, dolguyla dolar
    tex = np.asarray(Image.open(io.BytesIO(result.jpeg))).astype(float)

    def color_at(pred: np.ndarray) -> np.ndarray:
        av = np.flatnonzero(np.isin(atlas.vmapping, np.flatnonzero(pred)))
        uv = atlas.uvs[av]
        s = tex.shape[0]
        return np.median(
            tex[(uv[:, 1] * s).astype(int).clip(0, s - 1), (uv[:, 0] * s).astype(int).clip(0, s - 1)], 0
        )

    x, y, z = verts.T
    mid = np.abs(y) < 0.03
    return color_at((x < -0.06) & (np.abs(z) < 0.03) & mid), color_at((x > 0.06) & (np.abs(z) < 0.03) & mid)


def test_right_side_comes_from_right45(baked: tuple[np.ndarray, np.ndarray]) -> None:
    right_side, _ = baked
    assert right_side[1] > 200 and right_side[0] < 60 and right_side[2] < 60  # yeşil


def test_left_side_comes_from_left45(baked: tuple[np.ndarray, np.ndarray]) -> None:
    _, left_side = baked
    assert left_side[0] > 200 and left_side[1] > 200 and left_side[2] < 60  # sarı


def test_push_pull_fills_holes() -> None:
    color = np.zeros((64, 64, 3), np.float32)
    covered = np.zeros((64, 64), bool)
    color[:8, :8], covered[:8, :8] = 200, True
    filled = push_pull(color, covered)
    assert np.allclose(filled[:8, :8], 200, atol=1)
    assert filled[63, 63].min() > 100  # en uzak köşe bile komşu renge yaklaşır
