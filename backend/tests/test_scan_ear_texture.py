"""Kulağın dokusu, taramanın karelerinden (scan/ear_texture.py, Faz 2). Şablon kafa konuma bağlı bir desenle boyanır,
tarama kareleri ve kulağı kaymış gösteren bir fotoğraf üretilir. Yüz verisi KULLANMAZ."""

from types import SimpleNamespace

import numpy as np
import pytest

from app.config import get_settings
from app.pipeline.flame.model import _find_flame_pkl
from app.pipeline.scan import ear_texture as T
from app.pipeline.scan import hair as H
from app.pipeline.scan.views import ScanView, sample_map
from app.pipeline.texture import bake_texture
from app.pipeline.texture.projection import Camera

cv2 = pytest.importorskip("cv2")
o3d = pytest.importorskip("open3d")

HAS_FLAME = _find_flame_pkl(get_settings().assets_dir / "flame") is not None
needs_flame = pytest.mark.skipif(not HAS_FLAME, reason="FLAME .pkl yok (assets/flame/, kayıtlı indirme)")
WIDTH, HEIGHT = 700, 700
K = np.array([[2600.0, 0.0, 350.0], [0.0, 2600.0, 350.0], [0.0, 0.0, 1.0]])


def _head() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from app.pipeline.flame.model import load_flame_data

    data = load_flame_data()
    v, f = data.v_template.astype(np.float64), data.faces.astype(np.int64)
    head_f = f[(f < 3931).all(axis=1)]
    return v, head_f, H._pinna(v, head_f)


def _camera(target: np.ndarray, az_deg: float, name: str) -> Camera:
    """target'a 45 cm'den, kişinin solundan (az 90 = tam yan) bakan kamera."""
    az = np.radians(az_deg)
    eye = target + 0.45 * np.array([np.sin(az), 0.15, np.cos(az)])
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross([0.0, -1.0, 0.0], z)
    x /= np.linalg.norm(x)
    rot = np.stack([x, np.cross(z, x), z])
    return Camera(name, K, rot, -rot @ eye, WIDTH, HEIGHT)


def _pattern(p: np.ndarray) -> np.ndarray:
    """Deri rengi (0–255), üstünde kulak kıvrımı boyunda (3–6 mm) düzensiz koyuluk."""
    fold = np.sin(p[..., 1] / 0.0011) + np.sin(p[..., 2] / 0.0009 + 2.0) + np.sin((p[..., 1] + p[..., 2]) / 0.0016)
    return np.array([190.0, 140.0, 115.0]) + 14.0 * fold[..., None]


def _photo(cam: Camera, v: np.ndarray, f: np.ndarray, tone: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    d = np.stack([xs.ravel(), ys.ravel(), np.ones(WIDTH * HEIGHT)], axis=1) @ np.linalg.inv(cam.K).T @ cam.R
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rays = np.concatenate([np.broadcast_to(cam.center, d.shape), d], axis=1).astype(np.float32)
    t = H._scene(v, f).cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64)
    hit = np.isfinite(t)
    rgb = np.where(hit[:, None], tone * _pattern(cam.center + np.where(hit, t, 0.0)[:, None] * d), 255.0)
    return np.clip(rgb, 0, 255).reshape(HEIGHT, WIDTH, 3).astype(np.uint8), hit.reshape(HEIGHT, WIDTH)


def _hair(fitted: list[bool], scan=None) -> H.HairMesh:
    """Kafanın çok üstünde tek üçgen: kulağı örtmez."""
    far = np.array([[0.0, 0.5, 0.0], [0.01, 0.5, 0.0], [0.0, 0.5, 0.01]], np.float32)
    hair = H.HairMesh(far, np.array([[0, 1, 2]]), np.zeros((3, 3), np.uint8), info={"ear_from_scan": fitted})
    hair.scan = scan
    return hair


@needs_flame
def test_kulak_bolgesi_yalniz_oturan_kulakta() -> None:
    v, f, pinna = _head()
    zone = T.ear_zone(f, [True, False])
    left = v[:, 0] > 0
    assert (zone[pinna & left] == 1).all() and not zone[~left].any() and not zone[3931:].any()
    assert 0 < ((zone > 0) & (zone < 1)).sum() < 200 and zone.max() == 1
    from app.eval.likeness import REGIONS, flame_region_labels

    assert not zone[flame_region_labels() == REGIONS.index("burun")].any()


def test_oturan_kulak_ya_da_tarama_yoksa_kaynak_yok(tmp_path) -> None:
    v, f = np.zeros((3, 3)), np.array([[0, 1, 2]])
    assert T.ear_patch(_hair([False, False], (tmp_path, [])), v, f) is None
    assert T.ear_patch(_hair([True, True]), v, f) is None


def test_kivrimlar_fotografta_bulunur_ilgisiz_desende_bulunmaz() -> None:
    rng = np.random.default_rng(0)
    band = cv2.GaussianBlur(rng.normal(size=(300, 300)).astype(np.float32), (0, 0), 6.0)
    px = rng.uniform(110, 190, (3000, 2))
    pixel = 0.25e-3  # 0,25 mm
    shift, corr = T._find_in_photo(sample_map(band, px + [23.0, -31.0]), band, px, pixel)
    assert np.abs(shift - [23.0, -31.0]).max() <= 0.5 and corr > 0.98

    other = cv2.GaussianBlur(rng.normal(size=(300, 300)).astype(np.float32), (0, 0), 6.0)
    fine = np.clip((px - 110) / 80 * 299, 0, 299)  # 200 bağımsız leke: rastlantıyla benzeşemez
    assert T._find_in_photo(sample_map(other, fine), band, px, pixel)[1] < T.FIND_MIN_CORR


def test_maskeli_ortalama_arka_plani_karistirmaz() -> None:
    inside = np.zeros((60, 60), np.float32)
    inside[:, :30] = 1.0
    image = np.where(inside[..., None] > 0, 80.0, 255.0).astype(np.float32).repeat(3, axis=2)
    blurred = T._inside_blur(image, inside, 5.0)
    assert np.abs(blurred[:, :30] - 80.0).max() < 0.1  # düz ortalamada kenarda ~165
    assert np.abs(T._inside_blur(image[..., 0], inside, 5.0)[:, :30] - 80.0).max() < 0.1


@needs_flame
def test_kulagin_dokusu_karelerden_tonu_kayan_fotograftan(tmp_path, monkeypatch) -> None:
    """Desen karelerden gelir. Fotoğrafın kamerası 9 mm yanlış ve fotoğraf %12 koyu: kulak fotoğrafta aranıp bulunur,
    renk onun tonuna iner; aranmasaydı kıvrımlar birbirine karışırdı."""
    v, f, pinna = _head()
    ear = pinna & (v[:, 0] > 0)
    center = v[ear].mean(axis=0)
    views = [ScanView(_camera(center, az, f"k{az}.jpg"), np.zeros(4)) for az in (50, 70, 90, 110, 130)]
    for name in ("images", "masks"):
        (tmp_path / name).mkdir()
    for view in views:
        rgb, hit = _photo(view.cam, v, f)
        cv2.imwrite(str(tmp_path / "images" / view.name), rgb[..., ::-1])
        cv2.imwrite(str(tmp_path / "masks" / f"{view.name}.png"), hit.astype(np.uint8) * 255)
    true = _camera(center, 80, "left90")
    image, hit = _photo(true, v, f, tone=0.88)
    wrong = Camera("left90", K, true.R, true.t + true.R @ np.array([0.0, 0.007, 0.0055]), WIDTH, HEIGHT)
    masks = {"left90": SimpleNamespace(person=hit)}

    rng = np.random.default_rng(1)
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    near = np.flatnonzero((np.linalg.norm(v[f].mean(axis=1) - center, axis=1) < 0.06) & (area > 1e-12))
    tri = rng.choice(near, 60000, p=area[near] / area[near].sum())
    raster = SimpleNamespace(tri_id=tri, bary=rng.dirichlet(np.ones(3), len(tri)))
    points = np.einsum("ij,ijk->ik", raster.bary, v[f[tri]])
    normals = H._vertex_normals(v, f)[f[tri]].mean(axis=1)

    def baked(photos, photo_masks):
        patch = T.ear_patch(_hair([True, False], (tmp_path, views)), v, f, photos, photo_masks)
        assert patch is not None
        return patch(raster, points, normals, None)

    at, color, share = baked((), None)
    assert (points[at, 0] > 0).all() and share.min() > 0 and share.max() <= 1 + 1e-9
    seen = (normals[at] @ [1.0, 0.0, 0.0] > 0.6) & (share > 0.99)
    want = _pattern(points[at])
    assert seen.sum() > 3000 and np.median(np.abs(color - want)[seen]) < 4.0  # desenin genliği ±40
    # hiçbir karenin görmediği texel (kepçenin içi) komşusundan dolar: boş kalan yok
    assert np.isfinite(color).all() and color.min() > 60

    shifts = []
    find = T._find_in_photo
    monkeypatch.setattr(T, "_find_in_photo", lambda *a: shifts.append((find(*a), a[3])) or shifts[-1][0])
    _, toned, _ = baked([(wrong, image)], masks)
    ((shift, corr), pixel) = shifts[0]
    assert np.linalg.norm(shift) * pixel == pytest.approx(0.0089, abs=0.0015) and corr > 0.7
    ratio = np.median((toned / color)[seen], axis=0)
    assert np.allclose(ratio, 0.88, atol=0.03)
    assert np.median(np.abs(toned - 0.88 * want)[seen]) < 6.0

    # fotoğrafta kulak yoksa (saçla örtülü: düz renk) arama tutmaz, ton çevredeki derinin ortalamasından gelir
    plain = np.where(hit[..., None], 0.88 * np.array([190.0, 140.0, 115.0]), 255.0).astype(np.uint8)
    skin = SimpleNamespace(person=hit, hair=np.zeros_like(hit), face_skin=hit, ears=hit, neck=hit, clothes=None)
    _, fallback, _ = baked([(wrong, plain)], {"left90": skin})
    assert np.allclose(np.median((fallback / color)[seen], axis=0), 0.88, atol=0.06)


def _ball() -> tuple[np.ndarray, np.ndarray, SimpleNamespace, list]:
    from app.pipeline.orchestrator import _ellipsoid_head, _placeholder_atlas

    v, f = _ellipsoid_head()
    rot = np.diag([1.0, -1.0, -1.0])
    cam = Camera("front", np.array([[950.0, 0, 300], [0, 950.0, 400], [0, 0, 1]]), rot, np.array([0, 0, 0.5]), 600, 800)
    return v, f, _placeholder_atlas(), [(cam, np.full((800, 600, 3), 120, np.uint8))]


def test_pisirme_kaynagi_payi_kadar_katar_bozulursa_fotograf_kalir() -> None:
    """share = 1 olan texel kaynağın rengini, 0,5 olan ortalamayı alır; fotoğrafın görmediği texel de kaynaktan dolar."""
    import io

    from PIL import Image

    v, f, atlas, views = _ball()

    def bake(patch):
        res = bake_texture(v, f, atlas, views, size=256, patch=patch)
        return np.asarray(Image.open(io.BytesIO(res.jpeg)).convert("RGB")).astype(float), res

    def patch(raster, points, normals, curve):
        right, back = (points[:, 0] < -0.03) & (points[:, 2] > 0.02), points[:, 2] < -0.05
        at = np.flatnonzero(right | back)
        return at, np.tile([200.0, 40.0, 40.0], (len(at), 1)), np.where(right[at], 0.5, 0.2)

    plain, _ = bake(None)
    mixed, res = bake(patch)
    assert "ear_texture" not in res.degraded
    red = mixed[..., 0] - mixed[..., 1]
    assert plain.std() < 4 and (np.abs(red - 80) < 12).mean() > 0.02  # yarı yarıya: (120 + 200) / 2 − (120 + 40) / 2
    assert (np.abs(red - 160) < 12).mean() > 0.1  # arkayı fotoğraf görmüyor: payı 0,2 olsa da bütünüyle kaynaktan

    def broken(*args):
        raise RuntimeError("sahte hata")

    kept, res = bake(broken)
    assert res.degraded == ["ear_texture"] and np.abs(kept - plain).max() <= 1
