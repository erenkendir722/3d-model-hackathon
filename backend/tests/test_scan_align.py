"""Taramayı FLAME'e hizalama (pipeline/scan/align.py): benzerlik dönüşümü ve üçgenleme, sentetik veriyle."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.pipeline.scan import align
from app.pipeline.scan.dense import ScanCamera, _quat_to_rot


def _rot(axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.radians(deg) / 2
    v = np.asarray(axis, float) / np.linalg.norm(axis)
    return _quat_to_rot(np.cos(a), *(v * np.sin(a)))


def test_umeyama_bilinen_benzerligi_bulur() -> None:
    rng = np.random.default_rng(0)
    src = rng.normal(size=(40, 3))
    R = _rot([0.2, 1.0, -0.3], 37.0)
    dst = 0.0123 * src @ R.T + np.array([0.1, -0.2, 0.05])
    s, R2, t = align.umeyama(src, dst)
    assert s == pytest.approx(0.0123, rel=1e-9)
    np.testing.assert_allclose(R2, R, atol=1e-9)
    np.testing.assert_allclose(t, [0.1, -0.2, 0.05], atol=1e-12)


def _cams(n: int = 8) -> list[ScanCamera]:
    K = np.array([[1500.0, 0, 540], [0, 1500.0, 960], [0, 0, 1]])
    cams = []
    for i, yaw in enumerate(np.linspace(-35, 35, n)):
        R = _rot([0, 1, 0], yaw)
        center = -R.T @ np.array([0, 0, 0]) + R.T @ np.array([0, 0, -5.0])  # başa 5 birim uzakta, ona bakar
        cams.append(ScanCamera(f"f{i}.jpg", R, -R @ center, K, np.array([0.02, -0.01, 0.0, 0.0]), 1080, 1920))
    return cams


def test_ucgenleme_noktalari_ve_aykiri_goruntuyu_ayiklar() -> None:
    cams = _cams()
    rng = np.random.default_rng(1)
    X = rng.normal(scale=0.3, size=(478, 3))
    obs = {}
    for k, cam in enumerate(cams):
        rvec, _ = cv2.Rodrigues(cam.R)
        px, _ = cv2.projectPoints(X, rvec, cam.t, cam.K, cam.dist)
        px = px.reshape(-1, 2) + rng.normal(scale=0.5, size=(478, 2))
        if k == 3:
            px[7] += 80.0  # bir görüşte 7. nokta yanlış bulunmuş
        obs[cam.name] = (px, 0.0)
    obs["profil.jpg"] = (np.zeros((478, 2)), 80.0)  # yaw sınırı dışında: kullanılmaz
    X2, err, views = align.triangulate(cams, obs)
    assert np.isfinite(X2).all()
    assert np.median(np.linalg.norm(X2 - X, axis=1)) < 0.01
    assert np.linalg.norm(X2[7] - X[7]) < 0.02 and views[7] == len(cams) - 1  # aykırı görüş atıldı
    assert np.nanmedian(err) < 1.5


def test_basin_arkasindaki_sahte_yuz_atilir() -> None:
    cams = _cams()
    obs = {c.name: (np.zeros((478, 2)), -yaw) for c, yaw in zip(cams, np.linspace(-35, 35, len(cams)), strict=True)}
    K, dist = cams[0].K, cams[0].dist

    def extra(name: str, R: np.ndarray, yaw: float) -> None:
        cams.append(ScanCamera(name, R, np.array([0.0, 0.0, 5.0]), K, dist, 1080, 1920))
        obs[name] = (np.zeros((478, 2)), yaw)

    extra("yukaridan.jpg", _rot([1, 0, 0], 45.0), 0.0)  # aynı yüz, 45° yukarıdan
    extra("arkadan.jpg", _rot([0, 1, 0], 170.0), 5.0)  # kamera arkada: saçta bulunan "yüz" kameraya bakıyor
    extra("arka_capraz.jpg", _rot([0, 1, 0], -120.0), 10.0)
    kept = align.true_faces(cams, obs)
    assert set(obs) - set(kept) == {"arkadan.jpg", "arka_capraz.jpg"}
    assert align.true_faces(cams[:2], obs) is obs  # iki kareyle ortak yön aranmaz
