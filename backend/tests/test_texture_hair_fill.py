"""Kafa arkası dolgusu (hair_fill.py): görülmeyen kafa arkası, ense ve tepe gerçek saç ve deri texel'lerinden.

Yalnız sentetik veri: UV küresi üstünde düzenli texel'ler ve düz renkli kamera görüntüleri; yüz verisi yok.
FLAME .pkl yoksa FLAME'li test atlanır.
"""

import io

import numpy as np
import pytest
from PIL import Image
from scipy.spatial import cKDTree

from app.config import get_settings
from app.pipeline.flame.model import _find_flame_pkl
from app.pipeline.texture import hair_fill
from app.pipeline.texture.hair_fill import back_region, fill_back_of_head

HAS_FLAME = _find_flame_pkl(get_settings().assets_dir / "flame") is not None
needs_flame = pytest.mark.skipif(not HAS_FLAME, reason="FLAME .pkl yok (assets/flame/, kayıtlı indirme)")
HAIR = np.array([60.0, 40.0, 30.0])
SKIN = np.array([200.0, 150.0, 130.0])
HAIR_DETAIL_STD = 12.0


def _sphere(r: float = 0.09, n_lat: int = 48, n_lon: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """UV küresi (y yukarı, kutuplar ayrı vertex): (V, 3) vertex, (F, 3) yüz."""
    th = np.linspace(0.0, np.pi, n_lat + 1)[1:-1]
    ph = np.linspace(0.0, 2 * np.pi, n_lon, endpoint=False)
    t, p = np.meshgrid(th, ph, indexing="ij")
    ring = np.stack([np.sin(t) * np.cos(p), np.cos(t), np.sin(t) * np.sin(p)], axis=-1).reshape(-1, 3)
    v = r * np.vstack([ring, [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]])
    top, bottom = len(ring), len(ring) + 1
    i, j = np.meshgrid(np.arange(n_lat - 2), np.arange(n_lon), indexing="ij")
    a, b = i * n_lon + j, i * n_lon + (j + 1) % n_lon
    quads = [np.stack([a, a + n_lon, b], -1), np.stack([b, a + n_lon, b + n_lon], -1)]
    js, last = np.arange(n_lon), (n_lat - 2) * n_lon
    caps = [
        np.stack([np.full(n_lon, top), js, (js + 1) % n_lon], -1),
        np.stack([np.full(n_lon, bottom), last + (js + 1) % n_lon, last + js], -1),
    ]
    faces = np.concatenate([q.reshape(-1, 3) for q in quads] + caps)
    return v, faces.astype(np.int64)


def _scene(
    seen_z: float = -0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Küre "kafa": y > 0 saç (koyu, gürültülü ayrıntı), altı deri. z > seen_z görülür, gerisi görülmez.

    Texel'ler her üçgende düzenli barycentric kafes (atlastaki gibi düzgün aralık, ~1,2 mm)."""
    v, f = _sphere()
    n = 5
    lattice = np.array([((i + 1 / 3) / n, (j + 1 / 3) / n) for i in range(n) for j in range(n - i)])
    one = np.column_stack([lattice, 1.0 - lattice.sum(axis=1)])
    tri_id = np.repeat(np.arange(len(f)), len(one))
    bary = np.tile(one, (len(f), 1)).astype(np.float32)
    pts = np.einsum("mk,mkd->md", bary, v[f[tri_id]]).astype(np.float32)
    nrm = (pts / np.linalg.norm(pts, axis=1, keepdims=True)).astype(np.float32)
    detail = np.random.default_rng(0).normal(0.0, HAIR_DETAIL_STD, (len(pts), 1))
    hair = pts[:, 1] > 0.0
    color = np.where(hair[:, None], HAIR + detail, SKIN + 0.3 * detail).astype(np.float32)
    seen = pts[:, 2] > seen_z
    color[~seen] = 0.0
    hair_frac = np.where(seen & hair, 1.0, 0.0).astype(np.float32)
    return f, tri_id, bary, pts, nrm, color, seen, hair_frac


def test_kafa_arkasi_gercek_sac_ve_deriyle_dolar() -> None:
    f, tri_id, bary, pts, nrm, color, seen, hair_frac = _scene()
    before, seen_before = color.copy(), seen.copy()
    col, cov = fill_back_of_head(f, tri_id, bary, pts, nrm, color, seen, seen, hair_frac=hair_frac)
    np.testing.assert_array_equal(color, before)  # girdiler değişmez
    np.testing.assert_array_equal(seen, seen_before)
    target = ~seen & back_region(pts)
    assert target.sum() > 20000
    assert cov[target].all()
    np.testing.assert_array_equal(cov[~target], seen[~target])
    np.testing.assert_array_equal(col[~target], color[~target])  # yalnız hedef değişir

    # Saç çizgisi kafa arkasında görülen yerdeki yükseklikte sürer: üstü saç, altı deri rengi
    y = pts[:, 1]
    up, down = target & (y > 0.03), target & (y < -0.03)
    np.testing.assert_allclose(col[up].mean(axis=0), HAIR, atol=6)
    np.testing.assert_allclose(col[down].mean(axis=0), SKIN, atol=6)

    # Sınıra yakın hedefe gerçek saç texel'lerinin ayrıntısı taşınır: düz renk ya da sentetik desen değil
    dist, _ = cKDTree(pts[seen]).query(pts)
    band = up & (dist > 0.008) & (dist < 0.03)
    assert band.sum() > 1000
    ratio = col[band].std(axis=0).mean() / color[seen & (y > 0.03)].std(axis=0).mean()
    assert 0.7 < ratio < 1.3

    # Sınırda dikiş yok: sınıra 2 mm'den yakın hedef, en yakın görülen texel'in kaba rengine yakın
    edge = up & (dist < 0.002)
    assert np.abs(col[edge].mean(axis=0) - HAIR).max() < 6


def test_bilinen_sac_cizgisi_tahminin_yerine_gecer() -> None:
    """Saç çizgisi biliniyorsa (hairline) kafa arkasında saç ve deri ona göre ayrılır; görülen yerdeki çizginin devamı
    (y = 0) sayılmaz. Görülen texel'ler değişmez."""
    f, tri_id, bary, pts, nrm, color, seen, hair_frac = _scene()
    line_y = 0.03
    asked = []

    def hairline(points, normals):
        asked.append((len(points), len(normals)))
        return line_y - points[:, 1]

    col, _ = fill_back_of_head(
        f, tri_id, bary, pts, nrm, color, seen, seen, hair_frac=hair_frac, hairline=hairline
    )
    target = ~seen & back_region(pts)
    assert asked == [(int(target.sum()),) * 2]
    dist, _ = cKDTree(pts[seen]).query(pts)
    far = target & (dist > 0.012)  # sınırda görülen texel'in rengi sürer
    y = pts[:, 1]
    for here, want in (((y < line_y - 0.004) & (y > 0.005), SKIN), (y > line_y + 0.004, HAIR)):
        assert (far & here).sum() > 500
        np.testing.assert_allclose(np.median(col[far & here], axis=0), want, atol=8)
    np.testing.assert_array_equal(col[seen], color[seen])


def test_gorulmeyen_on_boyun_da_ayni_alanla_dolar() -> None:
    f, tri_id, bary, pts, nrm, color, _, hair_frac = _scene()
    y, z = pts[:, 1], pts[:, 2]
    seen = (z > -0.02) & (y > -0.05)  # yaka: kürenin alt kısmı önden de görülmez
    color = np.where(seen[:, None], color, 0.0).astype(np.float32)
    hair_frac = np.where(seen, hair_frac, 0.0).astype(np.float32)
    col, cov = fill_back_of_head(f, tri_id, bary, pts, nrm, color, seen, seen, hair_frac=hair_frac)
    front_neck = ~seen & (y < hair_fill.NECK_Y) & (z > 0.02)
    back_neck = ~seen & (y < hair_fill.NECK_Y) & (z < -0.04)
    assert front_neck.sum() > 1000 and back_neck.sum() > 1000
    assert cov[front_neck].all()
    # Deri rengi sürer; ön boyun ile ense aynı alandan: arada düz renk dikişi yok
    np.testing.assert_allclose(col[front_neck].mean(axis=0), SKIN, atol=8)
    assert abs(col[front_neck].mean() - col[back_neck].mean()) < 6


def test_sinir_kumesi_en_yakin_kaynagi_korur() -> None:
    _, tri_id, _, pts, _, _, seen, _ = _scene()
    spacing = hair_fill._texel_spacing(tri_id, pts)
    assert 0.0008 < spacing < 0.0015  # kafesin aralığı (~1,2 mm)
    src = np.flatnonzero(seen)
    edge = hair_fill._boundary(pts, seen, spacing)
    assert np.isin(edge, src).all()
    assert len(edge) < 0.15 * len(src)  # arama ağacı küçülür
    query = pts[~seen]
    d_all, _ = cKDTree(pts[src]).query(query)
    d_edge, _ = cKDTree(pts[edge]).query(query)
    np.testing.assert_allclose(d_edge, d_all, rtol=0, atol=1e-9)  # aynı en yakın uzaklık


def test_ayna_texeli_yuzeye_izdusumle_bulunur() -> None:
    _, _, _, pts, nrm, _, seen, _ = _scene()
    cand = np.flatnonzero(seen)
    rng = np.random.default_rng(1)
    base = pts[rng.choice(cand, 4000, replace=False)].astype(np.float64)
    off_surface = base * rng.uniform(0.85, 1.1, (len(base), 1))  # yüzeyin 13 mm içi … 9 mm dışı
    far = pts[~seen & (pts[:, 2] < -0.07)][:500].astype(np.float64)  # görülen yerden ≥ 4 cm uzak
    query = np.vstack([off_surface, far])
    tol = np.full(len(query), 0.02)
    rows, u = hair_fill._mirror_texels(pts, nrm, cand, query, tol)
    np.testing.assert_array_equal(rows, np.arange(len(base)))  # uzaktakiler reddedilir
    _, i_exact = cKDTree(pts[cand]).query(query[rows])
    gap = np.linalg.norm(pts[u] - pts[cand[i_exact]], axis=1)
    assert np.median(gap) < 0.0015 and gap.max() < 0.004  # tam en yakının ~bir texel komşusu


def test_bloklu_toplam_tek_parca_toplamla_ayni(monkeypatch) -> None:
    rng = np.random.default_rng(0)
    corners, bary = rng.integers(0, 50, (3000, 3)), rng.random((3000, 3)).astype(np.float32)
    mask, values = rng.random(3000) < 0.7, rng.normal(size=(3000, 4)).astype(np.float32)
    whole_w, whole_sum = hair_fill._gather(corners, bary, mask, 60, values)
    w = bary[mask].astype(np.float64)
    assert np.array_equal(whole_w, np.bincount(corners[mask].ravel(), w.ravel(), 60))
    monkeypatch.setattr(hair_fill, "GATHER_BLOCK", 128)
    split_w, split_sum = hair_fill._gather(corners, bary, mask, 60, values)
    assert split_w.tobytes() == whole_w.tobytes() and split_sum.tobytes() == whole_sum.tobytes()
    assert hair_fill._gather(corners, bary, mask, 60)[1] is None
    assert not hair_fill._gather(corners, bary, np.zeros(3000, bool), 60, values)[1].any()


def test_kutu_genisletme_scipy_ile_ayni() -> None:
    from scipy.ndimage import binary_dilation

    rng = np.random.default_rng(0)
    for shape, frac in (((7, 9, 11), 0.05), ((30, 25, 40), 0.01), ((1, 4, 6), 0.3)):
        occ = rng.random(shape) < frac
        occ[0, 0, 0] = occ[-1, -1, -1] = True  # kenar hücreleri: dışarısı boş sayılır
        want = binary_dilation(occ, structure=np.ones((3, 3, 3), bool))
        assert np.array_equal(hair_fill._dilate_box3(occ), want)


def test_dolgu_kenar_durumlari() -> None:
    f, tri_id, bary, pts, nrm, color, seen, hair_frac = _scene()
    all_seen = np.ones(len(pts), bool)
    c, v = fill_back_of_head(f, tri_id, bary, pts, nrm, color, all_seen, all_seen, hair_frac=hair_frac)
    assert c is color and v is all_seen  # hedef yok
    few = np.zeros(len(pts), bool)
    few[np.flatnonzero(seen)[:50]] = True
    c, v = fill_back_of_head(f, tri_id, bary, pts, nrm, color, few, few, hair_frac=hair_frac)
    assert c is color and v is few  # kaynak çok az: dokunulmaz

    # Saç maskesi yok: tek sınıf; renk yine görülen texel'lerden, saç çizgisi kaba renkte sürer
    c, v = fill_back_of_head(f, tri_id, bary, pts, nrm, color, seen, seen)
    target = ~seen & back_region(pts)
    assert v[target].all()
    y = pts[:, 1]
    up, down = target & (y > 0.03), target & (y < -0.03)
    assert c[up].mean() < c[down].mean() - 50


@needs_flame
def test_flame_bake_kafa_arkasi_sac_cizgisini_surdurur() -> None:
    pytest.importorskip("open3d")
    pytest.importorskip("cv2")
    import app.pipeline.texture as tex
    from app.pipeline.export import vertex_normals
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.orchestrator import _atlas_for
    from app.pipeline.segmentation import Masks
    from app.pipeline.texture.projection import FLAME_HEAD_VERTEX_COUNT, Camera, texel_surface

    def camera(view: str, az_deg: float, d: float = 0.5, w: int = 600, h: int = 800) -> Camera:
        az = np.radians(az_deg)
        center = np.array([-np.sin(az) * d, 0.0, np.cos(az) * d])
        fwd = -center / np.linalg.norm(center)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        r = np.stack([right, np.cross(fwd, right), fwd])
        k = np.array([[1800.0, 0, w / 2], [0, 1800.0, h / 2], [0, 0, 1]])
        return Camera(view, k, r, -r @ center, w, h)

    data = load_flame_data()
    v, f = data.v_template.astype(np.float32), data.faces
    atlas = _atlas_for(v, f)
    # Kamera y = 0 yüksekliğinde ve yatay bakar: y = 0 düzlemi her derinlikte görüntünün orta satırına düşer.
    # Saç çizgisi orada: üstü saç (maskeli), altı deri.
    views, masks = [], {}
    for name, az in (
        ("front", 0.0),
        ("right45", 45.0),
        ("left45", -45.0),
        ("right90", 90.0),
        ("left90", -90.0),
    ):
        img = np.empty((800, 600, 3), np.uint8)
        img[:] = SKIN.astype(np.uint8)
        img[:400] = HAIR.astype(np.uint8)
        hair = np.zeros((800, 600), bool)
        hair[:400] = True
        masks[name] = Masks(person=np.ones((800, 600), bool), hair=hair, face_skin=~hair)
        views.append((camera(name, az), img))
    size = 512
    res = tex.bake_texture(v, f, atlas, views, size, masks=masks)
    assert "back_fill" not in res.degraded  # gerçek dolgu çalıştı, sentetik yedeğe düşülmedi

    texture = np.asarray(Image.open(io.BytesIO(res.jpeg)).convert("RGB")).reshape(-1, 3).astype(float)
    raster = atlas.raster(size)
    color = texture[raster.texel_index]
    points, _ = texel_surface(v, f, vertex_normals(v, f), raster.tri_id, raster.bary)
    on_head = (f[raster.tri_id] < FLAME_HEAD_VERTEX_COUNT).all(axis=1)
    x, y, z = points.T
    # Kafanın en arkası (orta hat): hiçbir görünüm görmez, dolguyla gelir
    back = on_head & (np.abs(x) < 0.02) & (z < z[on_head].min() + 0.02)
    up, down = back & (y > 0.02), back & (y < -0.02)
    assert up.sum() > 50 and down.sum() > 50
    assert np.abs(color[up].mean(axis=0) - HAIR).max() < 15
    assert np.abs(color[down].mean(axis=0) - SKIN).max() < 15
