"""Doku keskinliği: görünüm baskınlığı, video ağırlığı ve yüksek çözünürlüklü renk kaynağı (yalnız sentetik veri)."""

import io

import numpy as np
import pytest
from PIL import Image

from app.pipeline.texture import VIDEO_VIEW_WEIGHT, dominate, hires_sampling
from app.pipeline.texture.blending import sample
from app.pipeline.texture.projection import Camera


def _camera(view: str, az_deg: float = 0.0, d: float = 0.5, w: int = 60, h: int = 80) -> Camera:
    az = np.radians(az_deg)
    center = np.array([-np.sin(az) * d, 0.0, np.cos(az) * d])
    fwd = -center / np.linalg.norm(center)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(fwd, right), fwd])
    f = 1.6 * max(w, h)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    return Camera(view, K, R, -R @ center, w, h)


# ---------------------------------------------------------------- baskınlık


def test_dominate_keeps_best_view_and_suppresses_others() -> None:
    a = np.array([1.0, 0.5, 0.0, 0.2], np.float32)
    b = np.array([0.5, 0.5, 0.0, 0.0], np.float32)
    da, db = dominate([a, b], 6.0)
    np.testing.assert_allclose(da, [1.0, 0.5, 0.0, 0.2], rtol=1e-6)  # en iyi görünüm değişmez
    np.testing.assert_allclose(db, [0.5 * 0.5**6, 0.5, 0.0, 0.0], rtol=1e-5)  # eşitlikte ikisi de kalır
    assert (da > 0).tolist() == (a > 0).tolist()  # kapsama aynı


def test_dominate_with_zero_power_is_identity_per_texel() -> None:
    a = np.array([1.0, 0.25], np.float32)
    b = np.array([0.5, 1.0], np.float32)
    da, db = dominate([a, b], np.array([0.0, 4.0], np.float32))
    np.testing.assert_allclose([da[0], db[0]], [1.0, 0.5])  # güç 0: dokunulmaz
    np.testing.assert_allclose([da[1], db[1]], [0.25 * 0.25**4, 1.0], rtol=1e-5)


def test_dominate_equals_full_computation() -> None:
    """Üs yalnız sıfır olmayan texel'lerde alınır; sonuç bütün diziyle yapılan hesapla bit düzeyinde aynı."""
    rng = np.random.default_rng(7)
    weights = [np.where(rng.random(5000) < 0.4, rng.random(5000), 0.0).astype(np.float32) for _ in range(4)]
    power = np.where(rng.random(5000) < 0.3, 4.0 * rng.random(5000), 0.0).astype(np.float32)

    def full(ws: list[np.ndarray], p: np.ndarray | float) -> list[np.ndarray]:
        stack = np.stack(ws, axis=0)
        w_max = np.maximum(stack.max(axis=0, keepdims=True), 1e-8)
        stack *= (stack / w_max) ** np.asarray(p, np.float32)
        return list(stack)

    for p in (6.0, power):
        for got, want in zip(dominate(weights, p), full(weights, p), strict=True):
            assert np.array_equal(got, want)


# ---------------------------------------------------------------- yüksek çözünürlüklü kaynak


def _gradient(w: int, h: int) -> np.ndarray:
    """Piksel merkezinde doğrusal renk: bilineer örnek her çözünürlükte aynı sürekli konumu verir."""
    xs = (np.arange(w) + 0.5) / w
    ys = (np.arange(h) + 0.5) / h
    gx, gy = np.meshgrid(xs, ys)
    return (
        np.stack([40 + 180 * gx, 30 + 200 * gy, 120 + 60 * gx * 0 + 60 * gy], axis=-1)
        .round()
        .astype(np.uint8)
    )


def test_hires_sampling_maps_pixels_to_the_same_place() -> None:
    cam = _camera("front", w=60, h=80)
    low, high = _gradient(60, 80), _gradient(150, 200)  # s = 2,5
    px = np.array([[10.0, 20.0], [33.3, 61.7], [0.5, 0.5], [58.0, 78.0]], np.float32)
    views, pxs = hires_sampling([(cam, low)], [px], {"front": high})
    assert views[0][1] is high
    np.testing.assert_allclose(pxs[0], (px + 0.5) * 2.5 - 0.5, rtol=1e-6)
    np.testing.assert_allclose(sample(high, pxs[0]), sample(low, px), atol=1.6)


def test_hires_sampling_ignores_mismatched_or_smaller_source() -> None:
    cam = _camera("front", w=60, h=80)
    low = _gradient(60, 80)
    px = np.array([[10.0, 20.0]], np.float32)
    for bad in (_gradient(150, 150), _gradient(30, 40), np.zeros((200, 150), np.uint8)):
        views, pxs = hires_sampling([(cam, low)], [px], {"front": bad})
        assert views[0][1] is low
        assert pxs[0] is px
    views, pxs = hires_sampling([(cam, low)], [px], {"left45": _gradient(150, 200)})  # başka görünüm
    assert views[0][1] is low


def test_bake_samples_color_from_source() -> None:
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    from app.pipeline.orchestrator import _ellipsoid_head, _placeholder_atlas
    from app.pipeline.texture import bake_texture

    verts, faces = _ellipsoid_head()
    cam = _camera("front", w=300, h=400)
    low = np.full((400, 300, 3), (200, 40, 40), np.uint8)
    high = np.full((1000, 750, 3), (40, 40, 200), np.uint8)  # aynı en-boy oranı, s = 2,5
    for multiband in (False, True):
        result = bake_texture(
            verts,
            faces,
            _placeholder_atlas(),
            [(cam, low)],
            size=128,
            multiband=multiband,
            sources={"front": high},
        )
        tex = np.asarray(Image.open(io.BytesIO(result.jpeg))).astype(np.float32)
        x, y, z = verts.T
        front = np.flatnonzero((z > 0.08) & (np.abs(x) < 0.02) & (np.abs(y) < 0.03))
        uv = _placeholder_atlas().uvs[np.isin(_placeholder_atlas().vmapping, front)]
        rows, cols = (uv[:, 1] * 128).astype(int).clip(0, 127), (uv[:, 0] * 128).astype(int).clip(0, 127)
        np.testing.assert_allclose(np.median(tex[rows, cols], axis=0), [40, 40, 200], atol=6)


def test_video_frames_yield_to_photos() -> None:
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    from app.pipeline.orchestrator import _ellipsoid_head, _placeholder_atlas
    from app.pipeline.texture import bake_texture

    verts, faces = _ellipsoid_head()
    photo = np.full((400, 300, 3), (180, 120, 100), np.uint8)
    video = np.full((400, 300, 3), (60, 160, 60), np.uint8)
    views = [(_camera("front", w=300, h=400), photo), (_camera("video_0", w=300, h=400), video)]
    result = bake_texture(
        verts, faces, _placeholder_atlas(), views, size=128, multiband=False, video_tone=False
    )
    tex = np.asarray(Image.open(io.BytesIO(result.jpeg))).astype(np.float32)
    x, y, z = verts.T
    front = np.flatnonzero((z > 0.08) & (np.abs(x) < 0.02) & (np.abs(y) < 0.03))
    uv = _placeholder_atlas().uvs[np.isin(_placeholder_atlas().vmapping, front)]
    rows, cols = (uv[:, 1] * 128).astype(int).clip(0, 127), (uv[:, 0] * 128).astype(int).clip(0, 127)
    got = np.median(tex[rows, cols], axis=0)
    # aynı açıdan iki görünüm: video ağırlığı VIDEO_VIEW_WEIGHT → renk fotoğrafa o oranda yakın
    expect = (np.array([180, 120, 100]) + VIDEO_VIEW_WEIGHT * np.array([60, 160, 60])) / (
        1 + VIDEO_VIEW_WEIGHT
    )
    np.testing.assert_allclose(got, expect, atol=6)


# ---------------------------------------------------------------- orkestratör: kaynak çözünürlüğü


def test_texture_sources_scale_with_atlas(tmp_path) -> None:
    from app.pipeline import orchestrator as orc

    path = tmp_path / "front.jpg"
    Image.fromarray(_gradient(300, 400)).resize((3000, 4000)).save(path, quality=90)
    ctx = orc.Context(inputs=orc.JobInputs(photos={"front": path}))
    cam = _camera("front", w=1200, h=1600)
    assert orc._texture_sources(ctx, [cam], 1600) is None  # atlas kamera görüntüsünden büyük değil
    hi = orc._texture_sources(ctx, [cam, _camera("video_0", w=720, h=1280)], 3072)
    assert hi is not None and set(hi) == {"front"}
    assert hi["front"].shape == (3072, 2304, 3)  # uzun kenar en çok atlas kenarı kadar
    full = orc._texture_sources(ctx, [cam], 4096)
    assert full is not None and full["front"].shape == (4000, 3000, 3)  # 4096'da tam çözünürlük
    small = tmp_path / "small.jpg"
    Image.fromarray(_gradient(300, 400)).save(small)  # kaynak kameradan küçük: kullanılmaz
    ctx_small = orc.Context(inputs=orc.JobInputs(photos={"front": small}))
    assert orc._texture_sources(ctx_small, [cam], 3072) is None
