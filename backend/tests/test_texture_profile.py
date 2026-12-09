"""Profil kamerasının kontura hizalanması, yan bölge, kıyafet sönümü ve FLAME dolguları (boyun, göz küresi).

Sentetik mesh ve maskeler; yüz verisi yok.
"""

import numpy as np
import pytest

pytest.importorskip("open3d")
cv2 = pytest.importorskip("cv2")

import app.pipeline.texture as tex
from app.pipeline.texture.profile_align import _render_mask, register_profile
from app.pipeline.texture.projection import Camera, clothes_fade, project


def _bump(y: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((y - mu) / sigma) ** 2)


def _front_depth(y: np.ndarray) -> np.ndarray:
    """Ön yarının z yarıçapı: kaş, burun, dudak, dudak altı çukuru, çene (yan görünümde dalgalı kontur)."""
    return (
        0.095
        + 0.008 * _bump(y, 0.045, 0.008)
        + 0.025 * _bump(y, 0.0, 0.010)
        + 0.006 * _bump(y, -0.035, 0.006)
        - 0.006 * _bump(y, -0.055, 0.006)
        + 0.010 * _bump(y, -0.075, 0.008)
    )


def _profile_head(n_lat: int = 48, n_lon: int = 72) -> tuple[np.ndarray, np.ndarray]:
    """UV küre tabanlı kapalı 'baş' (FLAME baş köşe sayısından az, hepsi baş sayılır)."""
    rx, ry = 0.075, 0.12
    th = np.linspace(0.0, np.pi, n_lat)[1:-1]
    ph = np.linspace(0.0, 2 * np.pi, n_lon, endpoint=False)
    tt, pp = np.meshgrid(th, ph, indexing="ij")
    y = ry * np.cos(tt)
    front = np.sin(pp)
    rz = np.where(front > 0, _front_depth(y), 0.09)
    grid = np.stack([rx * np.sin(tt) * np.cos(pp), y, rz * np.sin(tt) * front], axis=-1).reshape(-1, 3)
    verts = np.vstack([grid, [[0.0, ry, 0.0], [0.0, -ry, 0.0]]])
    rows, top, bottom = len(th), len(grid), len(grid) + 1
    faces = []
    for i in range(rows - 1):
        for j in range(n_lon):
            a, b = i * n_lon + j, i * n_lon + (j + 1) % n_lon
            c, d = a + n_lon, b + n_lon
            faces += [(a, b, d), (a, d, c)]
    for j in range(n_lon):
        faces.append((top, (j + 1) % n_lon, j))
        k = (rows - 1) * n_lon
        faces.append((bottom, k + j, k + (j + 1) % n_lon))
    return verts.astype(np.float64), np.asarray(faces, np.int64)


def _side_camera(f: float = 1600.0, d: float = 0.8, w: int = 800, h: int = 900) -> Camera:
    """+X tarafından −X'e bakan profil kamerası (+Y yukarı)."""
    r = np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]])
    k = np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])
    return Camera("right90", k, r, np.array([0.0, 0.0, d]), w, h)


def _apply_similarity(cam: Camera, s: float, theta_deg: float, shift: tuple[float, float]) -> Camera:
    th = np.radians(theta_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    rz = np.eye(3)
    rz[:2, :2] = rot
    k = cam.K.copy()
    k[0, 0] *= s
    k[1, 1] *= s
    k[:2, 2] = s * rot @ cam.K[:2, 2] + np.asarray(shift)
    return Camera(cam.view, k, rz @ cam.R, rz @ cam.t, cam.width, cam.height)


def _anchors() -> dict[str, np.ndarray]:
    ys = {"glabella": 0.045, "nasion": 0.025, "pronasale": 0.0, "subnasale": -0.015, "chin": -0.075}
    out = {}
    for name, y in ys.items():
        yy = np.array([y])
        out[name] = np.array([0.0, y, float(_front_depth(yy)[0] * np.sqrt(1 - (y / 0.12) ** 2))])
    return out


def test_register_profile_recovers_scale_rotation_and_shift() -> None:
    verts, faces = _profile_head()
    est = _side_camera()
    true = _apply_similarity(est, 1.06, 5.0, (12.0, -9.0))
    person = _render_mask(verts, faces, true, 1.0)
    reg = register_profile(verts, faces, est, person, _anchors())
    assert reg is not None
    # Burunsuz kontur boyunca kayma (ölçek ↔ dikey öteleme) zayıf belirlidir: kontur farkı ~1.5 px'e iner,
    # noktalar konturda birkaç px kayabilir. Kaba kameranın 25 px'lik hatasına göre yine büyük düzelme.
    assert reg.scale == pytest.approx(1.06, abs=0.04)
    assert reg.rotation_deg == pytest.approx(5.0, abs=1.5)
    assert reg.after_px < 3.0 < reg.before_px
    pts = np.stack(list(_anchors().values()))
    before = np.linalg.norm(project(pts, est)[0] - project(pts, true)[0], axis=1)
    err = np.linalg.norm(project(pts, reg.camera)[0] - project(pts, true)[0], axis=1)
    assert err.max() < 10.0 and err.mean() < 0.4 * before.mean()


def test_register_profile_rejects_mismatched_mask() -> None:
    verts, faces = _profile_head()
    est = _side_camera()
    assert register_profile(verts, faces, est, np.ones((10, 10), bool), _anchors()) is None


def test_side_zone_only_behind_the_cheeks() -> None:
    pts = np.array(
        [
            [0.0, 0.0, 0.10],  # yüz ortası
            [0.045, 0.0, 0.05],  # yanak önü
            [0.07, 0.0, -0.02],  # sol kulak arkası
            [-0.07, 0.05, -0.05],  # sağ yan saç
        ],
        np.float32,
    )
    zone = tex.side_zone(pts)
    assert zone[0] == 0.0 and zone[1] == 0.0
    assert zone[2] == pytest.approx(1.0) and zone[3] == pytest.approx(1.0)


def test_clothes_fade_drops_skin_next_to_the_collar() -> None:
    person = np.zeros((100, 60), bool)
    person[10:, 10:50] = True
    keep = person.copy()
    keep[70:] = False  # alt kısım kıyafet
    fade = clothes_fade(person, keep, near_px=5, fade_px=10)
    assert fade is not None and fade.shape == person.shape
    assert fade[68, 30] == 0.0  # yakaya 2 px
    assert 0.4 < fade[59, 30] < 0.8  # 11 px: geçiş
    assert fade[30, 30] == 1.0
    assert clothes_fade(person, person) is None


def test_fill_neck_uses_bright_skin_not_collar_shadow() -> None:
    rng = np.random.default_rng(0)
    n = 600
    pts = np.stack(
        [rng.uniform(-0.04, 0.04, n), rng.uniform(-0.11, -0.07, n), rng.uniform(-0.05, 0.05, n)], axis=1
    ).astype(np.float32)
    covered = pts[:, 1] > -0.085  # üst boyun görülür
    col = np.zeros((n, 3), np.float32)
    col[covered] = (200, 160, 140)
    shadow = covered & (pts[:, 1] < -0.08)  # görülen ama yaka gölgesi
    col[shadow] = (60, 40, 40)
    nape = ~covered & (pts[:, 2] < tex.NECK_BACK_Z)
    tex._fill_neck(col, covered, pts)
    filled = (pts[:, 1] <= -0.085) & ~nape
    assert covered[filled].all()
    assert col[filled].mean(axis=1).min() > 150
    assert not covered[nape].any()  # ense kafa arkası dolgusuna kalır


def test_region_fill_leaves_the_neck_to_the_back_fill() -> None:
    from app.pipeline.texture.hair_fill import back_region

    rng = np.random.default_rng(2)
    n = 400
    pts = np.stack(
        [rng.uniform(-0.04, 0.04, n), rng.uniform(-0.11, -0.07, n), rng.uniform(0.0, 0.05, n)], axis=1
    ).astype(np.float32)
    covered = pts[:, 1] > -0.085
    col = np.where(covered[:, None], 180.0, 0.0).astype(np.float32)
    regions = tex._TexelRegions(
        cavity=np.zeros(n, np.float32), ao=np.zeros(n, np.float32), eyeball=np.zeros(n, bool), eye_skin=np.zeros(n, bool)
    )
    cov = tex._fill_flame_regions(col, covered, pts, regions, None)
    np.testing.assert_array_equal(cov, covered)  # ön boyun düz renge boyanmaz
    assert back_region(pts[~covered]).all()  # kafa arkası dolgusunun hedefi


def test_eyeball_outside_aperture_takes_lid_color() -> None:
    rng = np.random.default_rng(1)
    n = 300
    pts = (rng.uniform(-0.01, 0.01, (n, 3)) + np.array([0.03, 0.03, 0.06])).astype(np.float32)
    eyeball = np.arange(n) < 100
    covered = (np.arange(n) < 30) | ~eyeball  # açıklıktan görülen küre + kapak
    col = np.zeros((n, 3), np.float32)
    col[:30] = 240.0
    col[~eyeball] = (180, 120, 100)
    regions = tex._TexelRegions(
        cavity=np.zeros(n, np.float32), ao=np.zeros(n, np.float32), eyeball=eyeball, eye_skin=~eyeball
    )
    cov = tex._fill_flame_regions(col, covered, pts, regions, None)
    assert cov[:100].all()
    np.testing.assert_allclose(col[30:100], np.tile([180, 120, 100], (70, 1)), atol=1.0)
    np.testing.assert_allclose(col[:30], 240.0)
