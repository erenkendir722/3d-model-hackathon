"""Taramanın kareleri kanonik çerçevede (scan/views.py, Faz 2.8), sentetik geometriyle. Yüz verisi KULLANMAZ."""

from pathlib import Path

import numpy as np
import pytest

from app.pipeline.scan import dense, views
from app.pipeline.scan.align import Alignment
from app.pipeline.texture.projection import Visibility

cv2 = pytest.importorskip("cv2")
o3d = pytest.importorskip("open3d")

K = np.array([[600.0, 0.0, 200.0], [0.0, 600.0, 150.0], [0.0, 0.0, 1.0]])
DIST = np.array([0.05, -0.02, 0.001, -0.002])


def _sphere(radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = o3d.geometry.TriangleMesh.create_sphere(radius, 30)
    v = np.asarray(m.vertices, np.float64)
    return v, np.asarray(m.triangles, np.int64), v / np.linalg.norm(v, axis=1, keepdims=True)


def _camera(yaw_deg: float, turn: np.ndarray, scale: float, shift: np.ndarray, name: str) -> dense.ScanCamera:
    """Kanonik çerçevede kökene 0,6 m'den bakan kamera, taramanın (dönmüş, ölçekli) çerçevesinde yazılmış."""
    yaw = np.radians(yaw_deg)
    eye = 0.6 * np.array([np.sin(yaw), 0.0, np.cos(yaw)])
    z = -eye / np.linalg.norm(eye)
    x = np.cross([0.0, -1.0, 0.0], z)
    rot = np.stack([x, np.cross(z, x), z])  # kanonik → kamera
    # kanonik = ölçek · turn · tarama + shift; COLMAP'te kamera merkezi taramanın biriminde
    center = turn.T @ (eye - shift) / scale
    r = rot @ turn
    return dense.ScanCamera(name, r, -r @ center, K, DIST, 400, 300)


def _scan(yaws: list[float]) -> tuple[list[dense.ScanCamera], Alignment]:
    turn = cv2.Rodrigues(np.array([0.3, -0.8, 0.2]))[0]
    shift = np.array([0.02, -0.05, 0.4])
    al = Alignment(0.12, turn, shift, 0.0, used=9, triangulated=9, reproj_px=0.0, iris_scale=None, frames=len(yaws))
    return [_camera(y, turn, al.scale, al.t, f"k{i}.jpg") for i, y in enumerate(yaws)], al


def test_kare_kanonik_cercevede_ayni_piksele_duser() -> None:
    cams, al = _scan([0.0, 40.0])
    pts = np.random.default_rng(0).uniform(-0.08, 0.08, (50, 3))
    in_scan = (pts - al.t) @ al.R / al.scale
    for cam, view in zip(cams, views.scan_views(cams, al), strict=True):
        px, ok = dense.frame_projection(in_scan, cam)  # bozulmalı karedeki piksel
        assert ok.all() and np.allclose(views.raw_pixels(pts, view), px, atol=1e-3)
        assert np.linalg.norm(view.cam.center) == pytest.approx(0.6) and view.name == cam.name
        assert view.pixel_m(np.zeros((1, 3))) == pytest.approx(0.6 / 600.0)


def test_bakis_ortulende_ve_kadraj_disinda_sifir() -> None:
    v, f, n = _sphere(0.09)
    cams, al = _scan([0.0])
    view = views.scan_views(cams, al)[0]
    vis = Visibility(v.astype(np.float32), f)
    cos = views.facing(view, v, n, vis, 0.3)
    front = v[:, 2] / 0.09
    assert (cos[front < 0.2] == 0).all() and cos.max() == pytest.approx(1.0, abs=0.01)
    assert (cos[cos > 0] > 0.3).all() and (cos[front > 0.6] > 0).all()
    outside = np.array([[0.5, 0.0, 0.0]])  # kadrajın dışında
    assert views.facing(view, outside, np.array([[0.0, 0.0, 1.0]]), vis, 0.0)[0] == 0.0


def test_piksel_ornegi_cok_nokta_ve_kanalda_ayni() -> None:
    ys, xs = np.mgrid[0:30, 0:50].astype(np.float32)
    px = np.random.default_rng(1).uniform([0, 0], [49, 29], (40_000, 2))  # cv2.remap'in satır sınırından çok
    assert np.allclose(views.sample_map(xs, px), px[:, 0], atol=0.05)
    both = views.sample_map(np.stack([xs, ys], axis=-1), px)
    assert both.shape == (40_000, 2) and np.allclose(both, px, atol=0.05)
    assert views.sample_map(xs, px[:0]).shape == (0,)


def test_sac_olasiligi_gorulen_yerde_maskeden_gorulmeyende_yok(tmp_path: Path) -> None:
    """Maske görüntünün üst yarısını saç sayar: kürenin üstü 1, altı 0, arkası bilinmiyor."""
    v, f, n = _sphere(0.09)
    cams, al = _scan([-30.0, 30.0])
    scan = views.scan_views(cams, al)
    (tmp_path / "masks_hair").mkdir()
    mask = np.zeros((300, 400), np.uint8)
    mask[:150] = 255
    cv2.imwrite(str(tmp_path / "masks_hair" / "k0.jpg.png"), mask)  # k1'in maskesi yok: sayılmaz

    p = views.hair_probability(tmp_path, scan, v, n, Visibility(v.astype(np.float32), f))

    toward = v @ scan[0].cam.center / (0.09 * 0.6)
    seen = np.isfinite(p)
    assert not seen[toward < 0.2].any() and seen[toward > 0.6].all()
    assert (p[seen & (v[:, 1] > 0.006)] > 0.99).all() and (p[seen & (v[:, 1] < -0.006)] < 0.01).all()
    assert views.hair_probability(tmp_path, scan, v[:0], n[:0], None).shape == (0,)
