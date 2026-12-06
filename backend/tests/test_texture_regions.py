"""FLAME doku bölge kuralları: burun deliği cebi, göz küresi/kapak açıklığı, kulak dolgusu.

Sentetik kamera ve düz renkli görüntüler; yüz verisi yok. FLAME .pkl yoksa FLAME'li testler atlanır.
"""

import io

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("open3d")
cv2 = pytest.importorskip("cv2")

import app.pipeline.texture as tex
from app.config import get_settings
from app.pipeline.export import vertex_normals
from app.pipeline.flame.model import _find_flame_pkl
from app.pipeline.texture.projection import (
    FLAME_HEAD_VERTEX_COUNT,
    MP_EYE_CONTOURS,
    Camera,
    Visibility,
    eye_aperture_mask,
    flame_nostril_cavity,
    texel_surface,
)

HAS_FLAME = _find_flame_pkl(get_settings().assets_dir / "flame") is not None
needs_flame = pytest.mark.skipif(not HAS_FLAME, reason="FLAME .pkl yok (assets/flame/, kayıtlı indirme)")
SKIN = (200, 150, 130)


def _camera(view: str, az_deg: float, d: float = 0.5, w: int = 600, h: int = 800) -> Camera:
    az = np.radians(az_deg)
    center = np.array([-np.sin(az) * d, 0.0, np.cos(az) * d])
    fwd = -center / np.linalg.norm(center)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    r = np.stack([right, np.cross(fwd, right), fwd])
    k = np.array([[1800.0, 0, w / 2], [0, 1800.0, h / 2], [0, 0, 1]])
    return Camera(view, k, r, -r @ center, w, h)


def test_goz_acikligi_maskesi_konturdan():
    lm = np.full((478, 2), np.nan)
    for c, (cx, cy) in zip(MP_EYE_CONTOURS, ((100.0, 100.0), (200.0, 100.0)), strict=True):
        ang = np.linspace(0, 2 * np.pi, len(c), endpoint=False)
        lm[list(c)] = np.stack([cx + 20 * np.cos(ang), cy + 10 * np.sin(ang)], axis=1)
    m = eye_aperture_mask(lm, None, 300, 200)
    assert m is not None and m[100, 100] == 1 and m[100, 200] == 1 and m[100, 150] == 0
    assert 2 * 0.8 * np.pi * 20 * 10 < m.sum() < 2 * 1.2 * np.pi * 20 * 10
    valid = np.ones(478, bool)
    valid[list(MP_EYE_CONTOURS[0])] = False
    one = eye_aperture_mask(lm, valid, 300, 200)
    assert one is not None and one[100, 100] == 0 and one[100, 200] == 1  # geçersiz göz çizilmez
    assert eye_aperture_mask(np.zeros((10, 2)), None, 300, 200) is None


def test_bolge_gecerliligi_kure_ici_kapak_disi_cep_sifir():
    cam = _camera("front", 0.0, w=40, h=40)
    aperture = np.zeros((40, 40), np.uint8)
    aperture[10:30, 10:30] = 1
    px = np.array([[20, 20], [2, 2], [20, 20], [2, 2], [20, 20]], np.float32)
    regions = tex._TexelRegions(
        cavity=np.array([0, 0, 0, 0, 1.0], np.float32),
        ao=np.zeros(5, np.float32),
        eyeball=np.array([True, True, False, False, False]),
        eye_skin=np.array([False, False, True, True, False]),
    )
    w = tex._apply_region_validity(np.ones(5, np.float32), px, cam, regions, aperture)
    # küre: açıklık içi kalır, dışı 0 | kapak: açıklık içi 0, dışı kalır | cep: her görünümde 0
    assert w.tolist() == [1.0, 0.0, 0.0, 1.0, 0.0]
    w_no = tex._apply_region_validity(np.ones(5, np.float32), px, cam, regions, None)
    assert w_no.tolist() == [1.0, 1.0, 1.0, 1.0, 0.0]  # maske yoksa yalnız cep kuralı


@needs_flame
def test_burun_cebi_ortam_ortmesiyle_bulunur():
    from app.pipeline.flame.embedding import find_anatomical_flame_vertices
    from app.pipeline.flame.model import load_flame_data

    data = load_flame_data()
    v, f = data.v_template.astype(np.float32), data.faces
    w, ao = flame_nostril_cavity(v, vertex_normals(v, f), Visibility(v, f))
    pocket = np.flatnonzero(w > 0.5)
    assert 70 <= len(pocket) <= 120  # iki cep, ~45'er vertex
    assert (pocket < FLAME_HEAD_VERTEX_COUNT).all()
    assert set(np.sign(v[pocket, 0]).tolist()) == {-1.0, 1.0}  # iki yanda da
    lm = find_anatomical_flame_vertices()
    for name in ("pronasale", "subnasale", "columella_point", "alare_left", "alare_right", "nasion"):
        assert w[lm[name]] == 0.0, name  # dış burun yüzeyi cebe girmez
    assert ao[pocket].mean() > 0.6


@needs_flame
def test_flame_bake_cep_karanlik_dis_burun_korunur():
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.orchestrator import _atlas_for

    data = load_flame_data()
    v, f = data.v_template.astype(np.float32), data.faces
    atlas = _atlas_for(v, f)
    img = np.zeros((800, 600, 3), np.uint8)
    img[:] = SKIN
    views = [(_camera("front", 0.0), img), (_camera("right45", 45.0), img), (_camera("left45", -45.0), img)]
    size = 512
    res = tex.bake_texture(v, f, atlas, views, size)
    texture = np.asarray(Image.open(io.BytesIO(res.jpeg)).convert("RGB")).reshape(-1, 3).astype(float)
    raster = atlas.raster(size)
    color = texture[raster.texel_index]
    normals = vertex_normals(v, f)
    points, _ = texel_surface(v, f, normals, raster.tri_id, raster.bary)
    regions = tex._flame_texel_regions(v, f, normals, raster, points, Visibility(v, f))
    lum = color.mean(axis=1)
    deep = regions.cavity > 0.95
    x, y, z = points.T
    outer_nose = (regions.cavity == 0) & (regions.ao < 0.2) & (np.abs(x) < 0.012) & (y > -0.02) & (z > 0.06)
    assert deep.sum() > 100 and outer_nose.sum() > 100
    assert np.abs(color[outer_nose].mean(axis=0) - SKIN).max() < 12  # dış burun fotoğraf rengini korur
    assert lum[deep].mean() < 0.6 * lum[outer_nose].mean()  # cep örtmeyle karanlık (cilt rengi değil)
