"""Burun deliği açıklığı (texture/nostril.py): eşik ve renk o kişinin fotoğraflarından seçilir.

Sentetik düzlem, iki çukur ve uzakta bir oluk; fotoğraf bilinen bir eşikle karartılır. Yüz verisi yok.
"""

import numpy as np
import pytest

pytest.importorskip("open3d")
pytest.importorskip("cv2")

import app.pipeline.texture as tex
from app.pipeline.texture import nostril
from app.pipeline.texture.projection import Camera, Visibility

SKIN = (200, 150, 130)
HOLE = (40, 12, 8)
TARGET = np.array([0.0, -0.015, 0.060])


def _plane(spacing: float = 0.001) -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(-0.022, 0.02201, spacing)
    ys = np.arange(-0.030, -0.00099, spacing)
    gx, gy = np.meshgrid(xs, ys)
    v = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.060)], axis=1)
    nx = len(xs)
    f = []
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a, c = j * nx + i, (j + 1) * nx + i
            f += [[a, a + 1, c], [a + 1, c + 1, c]]
    return v, np.asarray(f, np.int64)


def _ao(v: np.ndarray) -> np.ndarray:
    """İki çukur (x = ±6 mm, tepe 0,9) ve derin cepten ~12 mm uzakta sığ bir oluk (tepe 0,3)."""
    ao = np.zeros(len(v))
    for cx in (-0.006, 0.006):
        r2 = (v[:, 0] - cx) ** 2 + (v[:, 1] + 0.015) ** 2
        ao = np.maximum(ao, 0.9 * np.exp(-r2 / (2 * 0.003**2)))
    r2 = (v[:, 0] + 0.019) ** 2 + (v[:, 1] + 0.005) ** 2
    ao = np.maximum(ao, 0.3 * np.exp(-r2 / (2 * 0.002**2)))
    return np.where(ao > 0.02, ao, 0.0).astype(np.float32)


def _camera(view: str, yaw_deg: float, d: float = 0.4, size: int = 400) -> Camera:
    a = np.radians(yaw_deg)
    center = TARGET + d * np.array([-np.sin(a), 0.0, np.cos(a)])
    fwd = (TARGET - center) / np.linalg.norm(TARGET - center)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    r = np.stack([right, np.cross(fwd, right), fwd])
    k = np.array([[1500.0, 0, size / 2], [0, 1500.0, size / 2], [0, 0, 1]])
    return Camera(view, k, r, -r @ center, size, size)


def _photo(
    cam: Camera, v: np.ndarray, f: np.ndarray, level: np.ndarray, tau: float, vis: Visibility
) -> np.ndarray:
    """Düzlemin çizimi: bağlanma düzeyi > tau olan yer delik rengi, gerisi deri."""
    ys, xs = np.mgrid[0 : cam.height, 0 : cam.width]
    pix = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], axis=1)
    dirs = (pix @ np.linalg.inv(cam.K).T) @ cam.R
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    t_hit, prim, uv = vis.intersect(np.hstack([np.broadcast_to(cam.center, dirs.shape), dirs]))
    hit = np.isfinite(t_hit)
    fid = np.where(hit, prim, 0)
    bary = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
    px_level = np.where(hit, (bary * level[f[fid]]).sum(axis=1), 0.0)
    img = np.empty((xs.size, 3), np.uint8)
    img[:] = SKIN
    img[hit & (px_level > tau)] = HOLE
    return img.reshape(cam.height, cam.width, 3)


def _scene(tau: float | None):
    v, f = _plane()
    ao = _ao(v)
    vis = Visibility(v, f)
    level = nostril._basin(v, f, ao, np.flatnonzero(nostril.default_weight(ao) > 0.5))
    views = []
    for name, yaw in (("front", 0.0), ("video_1", 12.0), ("video_2", -12.0)):
        cam = _camera(name, yaw)
        if tau is None:
            img = np.empty((cam.height, cam.width, 3), np.uint8)
            img[:] = SKIN
        else:
            img = _photo(cam, v, f, level, tau, vis)
        views.append((cam, img))
    return v, f, ao, vis, views


def test_baglanma_duzeyi_sirti_ve_erisimi_gozetir() -> None:
    cols = [0.9, 0.6, 0.4, 0.1, 0.35, 0.3, 0.5, 0.5, 0.5, 0.5]  # x = 0 … 9 mm
    n = len(cols)
    v = np.array([[i * 0.001, j * 0.001, 0.0] for j in range(2) for i in range(n)])
    f = []
    for i in range(n - 1):
        f += [[i, i + 1, n + i], [i + 1, n + i + 1, n + i]]
    level = nostril._basin(v, np.asarray(f), np.asarray(cols * 2, np.float32), np.array([0, n]))
    np.testing.assert_allclose(level[:3], [0.9, 0.6, 0.4], atol=1e-6)  # çukurda örtmenin kendisi
    np.testing.assert_allclose(level[3:6], [0.1, 0.1, 0.1], atol=1e-6)  # sırtın ardı: sırtın düzeyi
    assert (level[7:n] == 0).all()  # derin cepten 6 mm'den uzak: delik olamaz


def test_yanlar_iki_cebin_arasindan_ayrilir() -> None:
    assert nostril._split_x(np.array([-0.009, -0.006, -0.004, 0.004, 0.005, 0.008])) == pytest.approx(0.0)
    assert nostril._split_x(np.array([0.001, 0.0015, 0.002, 0.0025])) is None  # tek küme


@pytest.mark.parametrize("tau", [0.25, 0.35])
def test_esik_fotograftaki_delikten_bulunur(tau: float) -> None:
    v, f, ao, vis, views = _scene(tau)
    opening = nostril.fit_nostril_opening(v, f, ao, views, vis)
    assert opening is not None
    assert opening.views == (3, 3)
    for side in (0, 1):
        assert abs(opening.tau[side] - tau) <= 0.026
        assert opening.iou[side] > 0.8 > opening.iou_default[side]
    np.testing.assert_allclose(opening.hole_rgb, HOLE, atol=1.0)
    w = opening.weight(v[:, 0])
    groove = (np.hypot(v[:, 0] + 0.019, v[:, 1] + 0.005) < 0.002) & (ao > 0.2)
    assert groove.any() and (w[groove] == 0).all()  # uzaktaki oluk deliğe girmez
    near = np.hypot(np.abs(v[:, 0]) - 0.006, v[:, 1] + 0.015)
    assert (w[near < 0.0025] > 0.99).all() and (w[near > 0.006] == 0).all()


def test_delik_gorunmuyorsa_eski_kural() -> None:
    v, f, ao, vis, views = _scene(None)
    assert nostril.fit_nostril_opening(v, f, ao, views, vis) is None


def test_fotograftan_delik_rengi_cebin_tamamina_uygulanir() -> None:
    m = 200
    rng = np.random.default_rng(0)
    points = np.column_stack(
        [rng.uniform(-0.01, 0.01, m), rng.uniform(-0.02, -0.01, m), np.full(m, 0.06)]
    ).astype(np.float32)
    cavity = np.zeros(m, np.float32)
    cavity[:50], cavity[50:60] = 1.0, 0.5
    regions = tex._TexelRegions(
        cavity=cavity,
        ao=np.where(cavity > 0, 0.3, 0.05).astype(np.float32),
        eyeball=np.zeros(m, bool),
        eye_skin=np.zeros(m, bool),
        hole_rgb=np.asarray(HOLE, np.float32),
    )
    color = np.full((m, 3), 180.0, np.float32)
    covered = np.ones(m, bool)
    covered[:50] = False  # cebin derini hiçbir görünümden örneklenmedi
    tex._fill_flame_regions(color, covered, points, regions, None)
    np.testing.assert_allclose(color[:50], np.tile(HOLE, (50, 1)), atol=1e-4)
    np.testing.assert_allclose(color[50:60], np.tile(0.5 * np.asarray(HOLE) + 90.0, (10, 1)), atol=1e-3)
    assert (color[60:] == 180.0).all()
