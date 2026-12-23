"""Tarama yoğun yüzeyinin saf parçaları (pipeline/scan/dense.py): model okuma, dönme, maske oylaması."""

import warnings
from types import SimpleNamespace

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


def test_gorus_alani_disi_kadraja_katlanmaz(tmp_path) -> None:
    """k1 < 0'da bozulma polinomu kadrajın çok dışındaki noktayı geri katlar: x_n = 3'te x_d = 3 · (1 − 0,1 · 9)
    = 0,3, yani piksel 130, kadrajın içi. Görüş alanı izdüşümden önce denetlendiği için sayılmaz; sonlu olmayan
    nokta da uyarı üretmeden atılır."""
    w, h = 200, 100
    K = np.array([[100.0, 0, 100], [0, 100.0, 50], [0, 0, 1]])
    cam = dense.ScanCamera("a.jpg", np.eye(3), np.array([0.0, 0.0, 5.0]), K, np.array([-0.1, 0, 0, 0]), w, h)
    cv2.imwrite(str(tmp_path / "a.jpg.png"), np.full((h, w), 255, np.uint8))
    pts = np.array(
        [
            [2.5, 0.0, 0.0],  # x_n = 0,5: kadrajda (x_d = 0,4875, piksel ~148,8)
            [15.0, 0.0, 0.0],  # x_n = 3: polinom kadraja katlıyor
            [np.nan, 0.0, 0.0],
            [np.inf, 1.0, 0.0],
            [1.0, 0.0, -4.999998],  # kameranın 2 µm önünde: normalize koordinat 5 · 10⁵
        ]
    )
    rvec, _ = cv2.Rodrigues(cam.R)
    folded, _ = cv2.projectPoints(pts[1:2], rvec, cam.t, cam.K, cam.dist)
    assert 0 <= folded.reshape(2)[0] < w  # sınamanın öncülü: eski yol bu noktayı kadrajda sayardı
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        px, inside = dense.frame_projection(pts, cam)
        frame, in_mask = dense.mask_votes(pts, [cam], tmp_path)
    assert inside.tolist() == [True, False, False, False, False]
    assert px[0] == pytest.approx([100 + 100 * 0.5 * (1 - 0.1 * 0.25), 50.0])
    assert np.isnan(px[1:]).all()
    assert frame.tolist() == [1, 0, 0, 0, 0]
    assert in_mask.tolist() == [1, 0, 0, 0, 0]
    x0, x1, y0, y1 = dense.fov_bounds(cam, margin=0.0)
    assert -3.0 < x0 < -1.0 and 1.0 < x1 < 3.0 and y0 < -0.5 and y1 > 0.5  # kenarın ötesi, katlanmanın berisi


def test_gorunurluk_dosyasi_okunur(tmp_path) -> None:
    lists = [[3, 1], [], [0, 2, 5]]
    body = [np.array([len(x), *x], "<u4") for x in lists]
    path = tmp_path / "fused.ply.vis"
    path.write_bytes(np.array([len(lists)], "<u8").tobytes() + b"".join(b.tobytes() for b in body))

    offsets, indices = dense.read_visibility(path)

    assert offsets.tolist() == [0, 2, 2, 5] and indices.tolist() == [3, 1, 0, 2, 5]
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError):
        dense.read_visibility(path)


def test_yuzey_kareleri_yolda_esit_aralikli_ve_net() -> None:
    yaw = np.radians(np.concatenate([np.zeros(100), np.linspace(0, 720, 300)]))  # önce kamera duruyor
    axes = np.stack([np.sin(yaw), np.zeros(400), np.cos(yaw)], axis=1)
    sharp = np.ones(400)
    sharp[200] = 5.0
    picked = dense.surface_frames(axes, sharp)
    assert picked == sorted(set(picked)) and 85 <= len(picked) <= 92 and 200 in picked
    assert sum(i < 99 for i in picked) <= 1
    assert dense.surface_frames(axes[:20], sharp[:20]) == list(range(20))  # az kare: hepsi


@pytest.mark.parametrize("n", [30, 400])
def test_yuzey_modeli_fazla_kareleri_siler_azsa_dokunmaz(
    tmp_path, monkeypatch: pytest.MonkeyPatch, n: int
) -> None:
    yaw = np.radians(np.linspace(0, 700, n))
    cams = [
        SimpleNamespace(
            name=f"frame_{i:05d}.jpg", R=np.array([[1, 0, 0], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
        )
        for i, a in enumerate(yaw)
    ]
    calls: list[list[str]] = []
    monkeypatch.setattr(dense, "run_colmap", lambda args, *_a, **_k: calls.append(args))
    monkeypatch.setattr(dense, "read_text_model", lambda _p: cams)
    model = tmp_path / "sparse" / "0"
    model.mkdir(parents=True)
    out = dense.surface_model(tmp_path, model)
    if n == 30:
        assert out == model and [c[0] for c in calls] == ["model_converter"]
        return
    dropped = (tmp_path / "surface_drop.txt").read_text(encoding="utf-8").split()
    assert out == tmp_path / "sparse_surface" and [c[0] for c in calls] == [
        "model_converter",
        "image_deleter",
    ]
    assert calls[0][2] == calls[1][2] == "sparse/0"  # yollar iş klasörüne göre
    assert dense.SURFACE_MIN_FRAMES <= n - len(dropped) <= dense.SURFACE_MAX_FRAMES
