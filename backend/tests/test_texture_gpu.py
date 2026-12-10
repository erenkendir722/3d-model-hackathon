"""Doku GPU yolları (torch CUDA) CPU yollarıyla aynı sonucu verir. CUDA yoksa atlanır. Yüz verisi yok.

GPU yolları: çok bantlı harmanlama (multiband_gpu.py), görünüm ağırlığı (projection_gpu.py), atlas dolgusu
(texture._fill_atlas). Hepsi hata verirse CPU'ya döner; burada iki yolun aynı yöntem olduğu denetlenir.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA yok")

CUDA = torch.device("cuda") if torch.cuda.is_available() else None


def _gpu(a: np.ndarray) -> "torch.Tensor":
    return torch.as_tensor(np.ascontiguousarray(a), device=CUDA)


@pytest.mark.parametrize("shape", [(64, 64), (37, 50), (5, 3)])
def test_pyramid_matches_opencv(shape: tuple[int, int]) -> None:
    from app.pipeline.texture.multiband_gpu import pyr_down, pyr_up

    rng = np.random.default_rng(1)
    img = (rng.random((*shape, 3)) * 255).astype(np.float32)
    down = pyr_down(_gpu(img).permute(2, 0, 1)).permute(1, 2, 0).cpu().numpy()
    np.testing.assert_allclose(down, cv2.pyrDown(img), atol=1e-3)
    up = pyr_up(_gpu(down).permute(2, 0, 1), shape).permute(1, 2, 0).cpu().numpy()
    np.testing.assert_allclose(up, cv2.pyrUp(down, dstsize=(shape[1], shape[0])), atol=1e-3)


@pytest.mark.parametrize("shape", [(64, 64), (45, 70)])
def test_push_pull_matches_cpu(shape: tuple[int, int]) -> None:
    from app.pipeline.texture.blending import push_pull
    from app.pipeline.texture.multiband import _push_pull
    from app.pipeline.texture.multiband_gpu import push_pull as push_pull_torch

    rng = np.random.default_rng(2)
    values = (rng.random((*shape, 3)) * 255).astype(np.float32)
    known = rng.random(shape) < 0.1
    gpu = push_pull_torch(_gpu(values).permute(2, 0, 1), _gpu(known)).permute(1, 2, 0).cpu().numpy()
    np.testing.assert_allclose(gpu, _push_pull(values, known), atol=1e-3)
    np.testing.assert_allclose(gpu, push_pull(values, known), atol=1e-3)  # atlas dolgusunun CPU yolu


def test_multiband_blend_matches_cpu() -> None:
    from app.pipeline.texture.multiband import _multiband_blend_cpu, lock_levels, resolve_levels
    from app.pipeline.texture.multiband_gpu import multiband_blend_torch

    size = 128
    yy, xx = np.mgrid[0:size, 0:size]
    texel_index = np.flatnonzero((((xx - 64) ** 2 + (yy - 64) ** 2) < 55**2).ravel())
    rng = np.random.default_rng(3)
    m = len(texel_index)
    weights = [np.where(rng.random(m) < 0.7, rng.random(m), 0.0).astype(np.float32) for _ in range(3)]
    images = [(rng.random((size * size, 3)) * 255).astype(np.float32) for _ in range(3)]

    def colors_of(v: int, seen: np.ndarray) -> np.ndarray:
        return images[v][texel_index[seen]]

    lock = np.clip(rng.random(m) * 2 - 0.5, 0, 1).astype(np.float32)
    cpu, cov_cpu = _multiband_blend_cpu(texel_index, size, weights, colors_of, lock=lock, lock_view=0)
    n_levels = resolve_levels(size, None)
    gpu, cov_gpu = multiband_blend_torch(
        texel_index,
        size,
        weights,
        colors_of,
        lock=lock,
        lock_view=0,
        n_levels=n_levels,
        lock_count=lock_levels(n_levels),
        device=CUDA,
    )
    assert np.array_equal(cov_cpu, cov_gpu)
    np.testing.assert_allclose(gpu[cov_cpu], cpu[cov_cpu], atol=0.01)


def test_view_weights_match_cpu() -> None:
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    from app.pipeline.export import vertex_normals
    from app.pipeline.orchestrator import _ellipsoid_head, _placeholder_atlas
    from app.pipeline.texture.projection import (
        Camera,
        Visibility,
        flame_ear_region,
        flame_front_lock,
        texel_surface,
        view_weights,
    )
    from app.pipeline.texture.projection_gpu import DeviceTexels

    verts, faces = _ellipsoid_head()
    raster = _placeholder_atlas().raster(256)
    points, normals = texel_surface(verts, faces, vertex_normals(verts, faces), raster.tri_id, raster.bary)
    vis = Visibility(verts, faces)
    # Bölge maskeleri FLAME çerçevesinde tanımlı; yer tutucu kafada da sıfır olmayan değerler alır
    lock, ear = flame_front_lock(points), flame_ear_region(points)
    texels = DeviceTexels(points, normals, lock, ear, CUDA)
    rng = np.random.default_rng(4)
    for view, az in (("front", 0.0), ("right45", 45.0), ("video_3", -70.0)):
        a = np.radians(az)
        center = np.array([-np.sin(a) * 0.5, 0.02, np.cos(a) * 0.5])
        fwd = -center / np.linalg.norm(center)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        R = np.stack([right, np.cross(fwd, right), fwd])
        K = np.array([[475.0, 0, 150], [0, 475.0, 200], [0, 0, 1]])
        cam = Camera(view, K, R, -R @ center, 300, 400)
        fg = rng.random((400, 300)).astype(np.float32)
        kw = {"fg_weight": fg, "front_lock": lock, "ear_mask": ear}
        w_gpu, px_gpu = view_weights(points, normals, cam, vis, device_texels=texels, **kw)
        w_cpu, px_cpu = view_weights(points, normals, cam, vis, **kw)
        assert (w_cpu > 0).mean() > 0.1
        np.testing.assert_allclose(px_gpu, px_cpu, atol=1e-3)
        assert ((w_gpu > 0) != (w_cpu > 0)).mean() < 1e-4  # görünürlük sınırında yuvarlama
        both = (w_gpu > 0) & (w_cpu > 0)
        np.testing.assert_allclose(w_gpu[both], w_cpu[both], rtol=1e-5, atol=1e-7)


def test_fill_atlas_matches_cpu_push_pull() -> None:
    from app.pipeline.texture import _fill_atlas
    from app.pipeline.texture.blending import push_pull

    rng = np.random.default_rng(5)
    color = (rng.random((96, 96, 3)) * 255).astype(np.float32)
    covered = rng.random((96, 96)) < 0.3
    out = _fill_atlas(color, covered)
    assert out.shape == color.shape and out.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(out, push_pull(color, covered), atol=1e-3)


def test_band_magnitudes_match_cpu() -> None:
    from app.pipeline.texture.detail import _band_magnitudes_cpu
    from app.pipeline.texture.multiband_gpu import band_magnitudes_torch

    size = 96
    rng = np.random.default_rng(6)
    texel_index = np.flatnonzero(rng.random(size * size) < 0.8)
    luma = (rng.random(len(texel_index)) * 255).astype(np.float32)
    known = rng.random(len(texel_index)) < 0.7
    gpu = band_magnitudes_torch(texel_index, size, luma, known, 2, CUDA)
    cpu = _band_magnitudes_cpu(texel_index, size, luma, known, 2)
    for g, c in zip(gpu, cpu, strict=True):
        np.testing.assert_allclose(g, c, atol=1e-2)


def test_multiband_band_gain_matches_cpu() -> None:
    from app.pipeline.texture.multiband import _multiband_blend_cpu, lock_levels, resolve_levels
    from app.pipeline.texture.multiband_gpu import multiband_blend_torch

    size = 96
    rng = np.random.default_rng(7)
    texel_index = np.arange(size * size)
    weights = [rng.random(size * size).astype(np.float32) for _ in range(3)]
    images = [(rng.random((size * size, 3)) * 255).astype(np.float32) for _ in range(3)]
    gains = [np.array([1.4, 1.2], np.float32), np.ones(2, np.float32), np.array([1.1, 1.0], np.float32)]

    def colors_of(v: int, seen: np.ndarray) -> np.ndarray:
        return images[v][texel_index[seen]]

    cpu, _ = _multiband_blend_cpu(texel_index, size, weights, colors_of, band_gain=gains)
    n_levels = resolve_levels(size, None)
    gpu, _ = multiband_blend_torch(
        texel_index,
        size,
        weights,
        colors_of,
        lock=None,
        lock_view=None,
        n_levels=n_levels,
        lock_count=lock_levels(n_levels),
        device=CUDA,
        band_gain=gains,
    )
    np.testing.assert_allclose(gpu, cpu, atol=0.02)
