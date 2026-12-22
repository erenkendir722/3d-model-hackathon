"""Tarama noktaları ve saç oyu (scan/points.py), sentetik veriyle."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.pipeline.scan import points
from app.pipeline.scan.dense import ScanCamera


def test_sac_oyu_yalniz_goren_karelerde(tmp_path) -> None:
    k = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
    cams = [ScanCamera(name, np.eye(3), np.zeros(3), k, np.zeros(4), 100, 100) for name in ("a", "b")]
    hair = np.zeros((100, 100), np.uint8)
    hair[45:56, 45:56] = 255
    cv2.imwrite(str(tmp_path / "a.png"), hair)
    cv2.imwrite(str(tmp_path / "b.png"), np.zeros((100, 100), np.uint8))
    pts = np.array([[0.0, 0.0, 1.0], [0.3, 0.0, 1.0], [0.0, 0.0, 1.0]])
    offsets = np.array([0, 2, 3, 3])  # 0: a ve b görür, 1: yalnız a (saç dışı), 2: hiçbiri
    indices = np.array([0, 1, 0])

    vote = points.hair_votes(pts, offsets, indices, cams, tmp_path)

    assert vote[0] == 0.5 and vote[1] == 0.0 and np.isnan(vote[2])


def test_bas_noktasinin_gorunurluk_satiri(tmp_path) -> None:
    o3d = pytest.importorskip("open3d")
    fused = np.random.default_rng(0).normal(size=(50, 3))
    rows = np.array([3, 7, 20, 41])
    (tmp_path / "dense").mkdir()
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(fused))
    o3d.io.write_point_cloud(str(tmp_path / "dense" / "fused.ply"), cloud)
    assert (
        points._fused_rows(tmp_path, fused[rows]).tolist() == rows.tolist()
    )  # indeksi yazılmamış eski tarama
    with pytest.raises(RuntimeError):
        points._fused_rows(tmp_path, fused[rows] + 0.5)
    np.save(tmp_path / "dense" / "head_index.npy", rows)
    assert (
        points._fused_rows(tmp_path, fused[rows] + 0.5).tolist() == rows.tolist()
    )  # yazılmışsa o kullanılır
