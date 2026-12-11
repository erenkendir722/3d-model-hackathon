"""Tarama yoğun yüzeyinin saf parçaları (pipeline/scan/dense.py): model okuma, dönme, maske oylaması."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.pipeline.scan import dense


def test_dordey_donmesi() -> None:
    np.testing.assert_allclose(dense._quat_to_rot(1, 0, 0, 0), np.eye(3), atol=1e-12)
    rz90 = dense._quat_to_rot(np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4))
    np.testing.assert_allclose(rz90 @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    r = dense._quat_to_rot(0.3, -0.5, 0.2, 0.7)
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)


def test_metin_modeli_okunur(tmp_path) -> None:
    (tmp_path / "cameras.txt").write_text(
        "# kamera\n1 OPENCV 2160 3840 3000 3010 1080 1920 0.01 -0.02 0.001 0.002\n", encoding="utf-8"
    )
    (tmp_path / "images.txt").write_text(
        "# kareler\n"
        "1 1 0 0 0 0.1 0.2 0.3 1 frame_00003.jpg\n"
        "100.5 200.5 -1 300 400 7\n"
        "2 0.7071068 0 0.7071068 0 0 0 1 1 frame_00009.jpg\n"
        "\n",
        encoding="utf-8",
    )
    cams = dense.read_text_model(tmp_path)
    assert [c.name for c in cams] == ["frame_00003.jpg", "frame_00009.jpg"]
    c = cams[0]
    assert (c.width, c.height) == (2160, 3840)
    np.testing.assert_allclose(c.K, [[3000, 0, 1080], [0, 3010, 1920], [0, 0, 1]])
    np.testing.assert_allclose(c.dist, [0.01, -0.02, 0.001, 0.002])
    np.testing.assert_allclose(c.t, [0.1, 0.2, 0.3])


def test_maske_oylamasi(tmp_path) -> None:
    w, h = 200, 100
    K = np.array([[100.0, 0, 100], [0, 100.0, 50], [0, 0, 1]])
    cam = dense.ScanCamera("a.jpg", np.eye(3), np.array([0.0, 0.0, 5.0]), K, np.zeros(4), w, h)
    mask = np.zeros((h, w), np.uint8)
    mask[:, :100] = 255  # görüntünün sol yarısı
    cv2.imwrite(str(tmp_path / "a.jpg.png"), mask)
    pts = np.array(
        [
            [-1.0, 0.0, 0.0],  # x = 80 px: maskede
            [1.0, 0.0, 0.0],  # x = 120 px: kadrajda, maske dışında
            [40.0, 0.0, 0.0],  # kadraj dışında
            [0.0, 0.0, -10.0],  # kameranın arkasında
        ]
    )
    frame, inside = dense.mask_votes(pts, [cam, cam], tmp_path)
    assert frame.tolist() == [2, 2, 0, 0]
    assert inside.tolist() == [2, 0, 0, 0]
    missing = dense.ScanCamera("yok.jpg", np.eye(3), np.zeros(3), K, np.zeros(4), w, h)
    frame, _ = dense.mask_votes(pts, [missing], tmp_path)  # maskesi olmayan kare sayılmaz
    assert frame.tolist() == [0, 0, 0, 0]
