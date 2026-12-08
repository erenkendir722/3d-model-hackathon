"""Doku v2 renk eşitleme (L*a*b*). Sentetik düz renkli görüntüler, yüz verisi yok."""

import io

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")

from app.pipeline.texture.blending import (
    AB_SHIFT_MAX,
    L_GAIN_RANGE,
    MIN_OVERLAP_TEXELS,
    ColorCorrection,
    _to_lab,
    apply_correction,
    color_correction,
)
from app.pipeline.texture.projection import Camera

SKIN = np.array([200.0, 150.0, 120.0])


def _delta_e(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(_to_lab(a[None]) - _to_lab(b[None])))


def test_correction_brings_darker_view_to_reference() -> None:
    ref = np.tile(SKIN, (2000, 1))
    darker = ref * [0.8, 0.8, 0.85]  # yan fotoğraf: daha karanlık, biraz soğuk
    corr = color_correction(ref, darker)
    assert corr.l_gain > 1.05
    fixed = apply_correction(darker, corr)
    assert _delta_e(fixed[0], SKIN) < 0.25 * _delta_e(darker[0], SKIN)


def test_correction_is_clamped_and_needs_enough_overlap() -> None:
    ref = np.tile([250.0, 250.0, 250.0], (2000, 1))
    other = np.tile([20.0, 120.0, 20.0], (2000, 1))  # örtüşme yanlış (ör. saç ↔ arka plan)
    corr = color_correction(ref, other)
    assert L_GAIN_RANGE[0] <= corr.l_gain <= L_GAIN_RANGE[1]
    assert abs(corr.a_shift) <= AB_SHIFT_MAX and abs(corr.b_shift) <= AB_SHIFT_MAX
    few = MIN_OVERLAP_TEXELS - 1
    assert color_correction(ref[:few], other[:few]) == ColorCorrection()


def test_identity_correction_returns_input_unchanged() -> None:
    rgb = np.tile(SKIN, (10, 1)).astype(np.float32)
    assert apply_correction(rgb, ColorCorrection()) is rgb


# ---------------------------------------------------------------- bütün doku


def _camera(view: str, az_deg: float, d: float = 0.5, w: int = 600, h: int = 800) -> Camera:
    az = np.radians(az_deg)
    center = np.array([-np.sin(az) * d, 0.0, np.cos(az) * d])
    fwd = -center / np.linalg.norm(center)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(fwd, right), fwd])
    K = np.array([[950.0, 0, w / 2], [0, 950.0, h / 2], [0, 0, 1]])
    return Camera(view, K, R, -R @ center, w, h)


def _flat(color: np.ndarray) -> np.ndarray:
    return np.broadcast_to(color.clip(0, 255).astype(np.uint8), (800, 600, 3)).copy()


def test_off_front_angle_orders_views() -> None:
    from app.pipeline.texture import off_front_deg

    assert off_front_deg(_camera("front", 0)) == pytest.approx(0, abs=1e-6)
    assert off_front_deg(_camera("right45", 45)) == pytest.approx(45, abs=1e-6)
    assert off_front_deg(_camera("left90", -90)) == pytest.approx(90, abs=1e-6)


def test_equalized_bake_reduces_side_color_difference() -> None:
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    from app.pipeline.orchestrator import _ellipsoid_head, _placeholder_atlas
    from app.pipeline.texture import bake_texture

    verts, faces = _ellipsoid_head()
    atlas = _placeholder_atlas()
    side = SKIN * [0.8, 0.8, 0.85]
    # yan görünümler listede önce: sıralama ön görünümü yine referans almalı
    views = [
        (_camera("right45", 45), _flat(side)),
        (_camera("left45", -45), _flat(side)),
        (_camera("front", 0), _flat(SKIN)),
    ]

    def side_color(equalize: bool) -> np.ndarray:
        result = bake_texture(verts, faces, atlas, views, size=256, equalize=equalize)
        tex = np.asarray(Image.open(io.BytesIO(result.jpeg))).astype(float)
        x, y, z = verts.T
        pred = (np.abs(x) > 0.06) & (np.abs(z) < 0.03) & (np.abs(y) < 0.03)  # yalnız yandan görülen yanaklar
        av = np.flatnonzero(np.isin(atlas.vmapping, np.flatnonzero(pred)))
        uv = atlas.uvs[av]
        s = tex.shape[0]
        rows, cols = (uv[:, 1] * s).astype(int).clip(0, s - 1), (uv[:, 0] * s).astype(int).clip(0, s - 1)
        if equalize:
            assert set(result.corrections) == {"right45", "left45"}  # ön görünüm referans, düzeltilmez
        return np.median(tex[rows, cols], 0)

    before = _delta_e(side_color(False), SKIN)
    after = _delta_e(side_color(True), SKIN)
    assert before > 5  # fark gerçekten var
    assert after < 0.4 * before


def test_equalize_reference_is_front_photo_even_when_a_video_frame_is_more_frontal() -> None:
    from app.pipeline.texture import equalize_rank

    def cam(view: str, pitch_deg: float, yaw_deg: float) -> Camera:
        p, y = np.radians(pitch_deg), np.radians(yaw_deg)
        fwd = np.array([np.sin(y) * np.cos(p), np.sin(p), -np.cos(y) * np.cos(p)])
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        R = np.stack([right, np.cross(fwd, right), fwd])
        return Camera(view, np.eye(3), R, np.zeros(3), 10, 10)

    cams = [cam("video_3", 2, 0), cam("left45", 18, -40), cam("front", 19, 0), cam("video_1", 15, 45)]
    ordered = [c.view for c in sorted(cams, key=equalize_rank)]
    assert ordered == ["front", "left45", "video_3", "video_1"]
