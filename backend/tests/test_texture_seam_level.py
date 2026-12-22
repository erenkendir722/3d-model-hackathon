"""Yüzde dikiş düzleme (texture/seam_level.py): sentetik atlas ve düz renkli fotoğraflar. Yüz verisi yok."""

import io
import logging

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

from app.config import REPO_ROOT
from app.pipeline.texture.multiband import multiband_blend
from app.pipeline.texture.seam_level import (
    face_weight,
    level_face,
    level_tone,
    smooth_in_mask,
    tone_reference,
    uv_islands,
)

TEXEL_M = 0.00025  # sentetik atlasta texel aralığı
SIZE = 512
needs_flame = pytest.mark.skipif(
    not any((REPO_ROOT / "assets" / "flame").glob("*.pkl"))
    if (REPO_ROOT / "assets" / "flame").is_dir()
    else True,
    reason="FLAME modeli yok (assets/flame)",
)


def _scene():
    """Yüzeyde yan yana A ve B parçası atlasta iki ayrı ada; her birinin UV komşusu alakasız bir ada (C koyu, D açık).

    İki görünümün tonu 12 farklı, ağırlıkları yüzey boyunca doğrusal değişir. Satır yönünde ince bir desen var."""
    s = np.full((SIZE, SIZE), np.nan)  # yüzey koordinatı (A: 0–149, B: 150–299)
    isl = np.full((SIZE, SIZE), -1)
    s[20:220, 20:170], isl[20:220, 20:170] = np.arange(150), 0
    s[260:460, 200:350], isl[260:460, 200:350] = np.arange(150, 300), 1
    isl[20:220, 174:330] = 2  # A'nın dikiş kenarına 4 texel uzakta
    isl[260:460, 40:196] = 3  # B'nin dikiş kenarına 4 texel uzakta
    ti = np.flatnonzero(isl.ravel() >= 0)
    s, isl = s.ravel()[ti], isl.ravel()[ti]
    detail = 6.0 * np.sin((ti // SIZE) * 2 * np.pi / 5)
    base = np.where(isl == 2, 30.0, np.where(isl == 3, 230.0, 150.0)) + detail
    w1 = np.where(isl == 2, 1.0, np.where(isl == 3, 0.0, np.nan_to_num(s) / 299))
    weights = [(1.0 - w1).astype(np.float32), w1.astype(np.float32)]
    images = [np.repeat(base[:, None], 3, 1), np.repeat(base[:, None] + 12.0, 3, 1)]
    blended, _ = multiband_blend(ti, SIZE, weights, lambda v, seen: images[v][seen])
    reference = images[0] * weights[0][:, None] + images[1] * weights[1][:, None]
    return ti, s, isl, blended, reference.astype(np.float32), detail


def _step(color: np.ndarray, s: np.ndarray) -> float:
    """Dikişin iki yanı (yüzeyde 0,5 mm içerisi) arasındaki ton basamağı."""
    return abs(float(color[(s >= 150) & (s < 152), 0].mean() - color[(s >= 148) & (s < 150), 0].mean()))


def _level(blended, reference, weight, ti, isl, known=None, measured=None):
    known = np.ones(len(ti), bool) if known is None else known
    measured = known if measured is None else measured
    return level_tone(blended, reference, known, measured, weight.astype(np.float32), ti, SIZE, isl, TEXEL_M)


def test_ada_sinirindaki_ton_basamagi_kalkar() -> None:
    ti, s, isl, blended, reference, _ = _scene()
    assert _step(blended, s) > 4.0  # hata üretiliyor: alakasız adaların tonu karışıyor
    assert _step(reference, s) < 0.5
    out = _level(blended, reference, np.ones(len(ti)), ti, isl)
    assert _step(out, s) < 0.1 * _step(blended, s)  # basamağın en az %90'ı kalkar


def test_ince_ayrinti_korunur() -> None:
    ti, s, isl, blended, reference, detail = _scene()
    # Ayrıntısız (düz) başvuru: ince ayrıntı ondan değil, çok bantlı sonuçtan gelmeli
    flat = reference - detail[:, None].astype(np.float32)
    out = _level(blended, flat, np.ones(len(ti)), ti, isl)
    inner = ((s > 20) & (s < 130)) & (ti // SIZE > 40) & (ti // SIZE < 200)
    gain = [np.polyfit(detail[inner], c[inner, 0], 1)[0] for c in (blended, out)]
    assert gain[0] > 0.9 and abs(gain[1] / gain[0] - 1.0) < 0.02


def test_agirliksiz_ve_gorulmeyen_texel_aynen_kalir() -> None:
    ti, _, isl, blended, reference, _ = _scene()
    weight = np.where(isl == 0, 1.0, 0.0)
    known = ti % SIZE != 100  # A'nın bir sütunu görülmüyor
    out = _level(blended, reference, weight, ti, isl, known=known)
    same = (isl != 0) | ~known
    assert np.array_equal(out[same], blended[same])
    assert not np.array_equal(out[~same], blended[~same])


def test_olcuye_girmeyen_texel_komsusunu_bozmaz() -> None:
    """Burun deliği cebi: rengi ölçüye girmez, ama düzeltme oraya da yumuşakça uzar."""
    ti, s, isl, blended, reference, _ = _scene()
    hole = (isl == 0) & (np.abs(s - 80) < 4) & (np.abs(ti // SIZE - 120) < 4)
    spoiled = reference.copy()
    spoiled[hole] = 0.0
    clean = _level(blended, reference, np.ones(len(ti)), ti, isl, measured=~hole)
    out = _level(blended, spoiled, np.ones(len(ti)), ti, isl, measured=~hole)
    assert np.allclose(out, clean, atol=1e-3)


def test_duzlestirme_maske_kenarinda_dogrusal_alani_bozmaz() -> None:
    yy, xx = np.mgrid[0:60, 0:80].astype(np.float32)
    mask = ((xx > 5) & (xx < 50) & (yy > 8) & (yy < 40)).astype(np.float32)
    field = (0.3 * xx - 0.2 * yy)[..., None]
    out, support = smooth_in_mask(field, mask, 6.0)
    inside = mask > 0
    assert np.abs(out - field)[inside].max() < 0.15  # düz ortalamada kenarda ~1,4 kayardı
    assert support[inside].min() > 0.2 and support[0, 79] == 0.0
    # Yalnız istenen pikseller: aynı değerler
    rows, cols = np.array([8, 20, 39]), np.array([5, 30, 49])
    some, some_support = smooth_in_mask(field, mask, 6.0, at=(rows, cols))
    assert np.array_equal(some, out[rows, cols]) and np.array_equal(some_support, support[rows, cols])


def test_ada_etiketi_ve_flame_disi_topoloji() -> None:
    faces = np.array([[0, 1, 2], [2, 1, 3], [4, 5, 6]])
    isl = uv_islands(faces, 7)
    assert isl[0] == isl[1] != isl[2]
    blended = np.ones((3, 3), np.float32)
    args = (
        None,
        None,
        None,
        blended,
        np.ones(3, bool),
        None,
        None,
        [],
        [],
        lambda i, k: pytest.fail("çağrılmamalı"),
    )
    assert level_face(np.zeros((10, 3)), faces, *args) is blended


PHOTO = np.array([180.0, 140.0, 120.0], np.float32)
CAST = np.array([190.0, 170.0, 160.0], np.float32)  # video: daha açık ve mavi


def _reference(photo_w: np.ndarray, min_texels: int = 100) -> np.ndarray:
    n = len(photo_w)
    weights = [photo_w.astype(np.float32), np.full(n, 0.15, np.float32), np.full(n, 0.15, np.float32)]
    names = ["front", "video_1", "video_2"]
    colors = [PHOTO, CAST, CAST]
    return tone_reference(
        names, weights, lambda i, k: np.tile(colors[i], (len(k), 1)), np.ones(n, bool), min_texels
    )


def test_basvuru_tonu_fotograftan_gelir() -> None:
    """Videonun açık-mavi tonu ne fotoğrafın gördüğü yere ne de yalnız videonun gördüğü yere geçer."""
    seen = np.arange(1000) < 600
    out = _reference(np.where(seen, 0.8, 0.0))
    assert np.allclose(out[seen], PHOTO, atol=1e-3)
    assert np.allclose(out[~seen], PHOTO, atol=0.5)


def test_basvuru_ortak_alan_azsa_video_oldugu_gibi() -> None:
    seen = np.arange(1000) < 50  # çarpan için yetersiz
    out = _reference(np.where(seen, 0.8, 0.0))
    assert np.allclose(out[seen], PHOTO, atol=1e-3) and np.allclose(out[~seen], CAST, atol=1e-3)


def test_basvuru_fotografsiz_butun_goruntulerin_ortalamasi() -> None:
    out = tone_reference(
        ["video_1", "video_2"],
        [np.full(10, 0.3, np.float32), np.full(10, 0.1, np.float32)],
        lambda i, k: np.tile([PHOTO, CAST][i], (len(k), 1)),
        np.ones(10, bool),
        1,
    )
    assert np.allclose(out, 0.75 * PHOTO + 0.25 * CAST, atol=1e-3)


def _regions() -> dict[str, np.ndarray]:
    """Değerlendirmedeki yüz bölgeleri: ad → (V,) maske."""
    from app.eval.likeness import REGIONS, flame_region_labels

    labels = np.asarray(flame_region_labels())
    return {name: labels == i for i, name in enumerate(REGIONS)}


@needs_flame
def test_yuz_agirligi_yuzde_bir_kulakta_boyunda_gozde_sifir() -> None:
    from app.pipeline.flame.model import load_flame_data

    v = load_flame_data().v_template.astype(np.float32)
    w, reg = face_weight(v), _regions()
    assert w[reg["burun"]].min() == 1.0 and w[reg["dudak"]].min() == 1.0
    assert min(w[reg[name]].mean() for name in ("alin", "yanak", "goz_cevresi")) > 0.8
    assert w[reg["kulak"]].max() == 0.0
    assert w[v[:, 1] < -0.1].max() == 0.0  # boyun
    assert w[3931:].max() == 0.0  # göz küreleri


# ---------------------------------------------------------------- bake_texture (FLAME + xatlas)


FRONT = np.array([180, 140, 120])  # ön fotoğrafın düz rengi


def _camera(view: str, az_deg: float):
    from app.pipeline.texture.projection import Camera

    d, w, h = 0.5, 600, 800
    az = np.radians(az_deg)
    center = np.array([-np.sin(az) * d, 0.0, np.cos(az) * d])
    fwd = -center / np.linalg.norm(center)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    r = np.stack([right, np.cross(fwd, right), fwd])
    k = np.array([[1800.0, 0, w / 2], [0, 1800.0, h / 2], [0, 0, 1]])
    return Camera(view, k, r, -r @ center, w, h)


def _flame_bake(video: tuple[int, int, int] | None = None, front: bool = True, **kwargs):
    """Düz renkli üç fotoğraf, 45°'ler ön fotoğraftan 25 açık ve 15 koyu; video: istenirse üç karenin tonu.
    Döner: sonuç, doku, yüzler, atlas, vertex."""
    from PIL import Image

    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.orchestrator import _atlas_for
    from app.pipeline.texture import bake_texture

    data = load_flame_data()
    v, f = data.v_template.astype(np.float32), data.faces.astype(np.int64)
    atlas = _atlas_for(v, f)
    views = []
    shots = [("front", 0.0, 0)] if front else []
    shots += [("right45", 45.0, -15), ("left45", -45.0, 25)]
    if video is not None:
        shots += [(f"video_{i}", az, np.array(video)) for i, az in enumerate((-50.0, -25.0, 25.0))]
    for name, az, tone in shots:
        img = np.empty((800, 600, 3), np.uint8)
        img[:] = FRONT + tone
        views.append((_camera(name, az), img))
    res = bake_texture(v, f, atlas, views, 1024, multiband=True, detail=False, **kwargs)
    return res, np.asarray(Image.open(io.BytesIO(res.jpeg)).convert("RGB")).astype(float), f, atlas, v


def _seam_steps(texture: np.ndarray, f: np.ndarray, atlas, v: np.ndarray) -> dict[str, np.ndarray]:
    """Bölge → UV dikişlerinde, kenarın iki yanından ~0,8 mm içerideki noktaların renk farkı (yeşil kanal)."""
    from app.eval.render import sample_texture
    from app.pipeline.export import vertex_normals
    from app.pipeline.texture.projection import Visibility, flame_nostril_cavity

    cavity, _ = flame_nostril_cavity(v, vertex_normals(v, f), Visibility(v, f))
    isl = uv_islands(atlas.faces, len(atlas.uvs))
    out = {}
    for name in ("alin", "yanak", "burun"):
        edges: dict[tuple[int, int], list[int]] = {}
        for t in np.flatnonzero((_regions()[name] & (cavity <= 0))[f].all(axis=1)):
            for i in range(3):
                a, b = sorted((int(f[t, i]), int(f[t, (i + 1) % 3])))
                edges.setdefault((a, b), []).append(int(t))
        uv = []  # dikiş kenarı başına art arda iki nokta
        for (a, b), tris in edges.items():
            if len(tris) != 2 or isl[tris[0]] == isl[tris[1]]:
                continue
            for t in tris:
                apex = next(int(i) for i in f[t] if i not in (a, b))
                height = np.linalg.norm(np.cross(v[b] - v[a], v[apex] - v[a])) / np.linalg.norm(v[b] - v[a])
                q = min(0.0008 / max(height, 1e-9), 0.6)
                bary = np.array([q if i == apex else (1 - q) / 2 for i in f[t]])
                uv.append(bary @ atlas.uvs[atlas.faces[t]])
        green = sample_texture(texture, np.array(uv))[:, 1] * 255
        out[name] = np.abs(green[::2] - green[1::2])
    return out


@needs_flame
def test_flame_bake_yuzde_dikis_basamagi_kalmaz_kulak_boyun_degismez() -> None:
    pytest.importorskip("open3d")
    off, t_off, f, atlas, v = _flame_bake(seam_level=False)
    on, t_on, *_ = _flame_bake(seam_level=True)
    assert on.degraded == [] and on.coverage == off.coverage
    before, after = _seam_steps(t_off, f, atlas, v), _seam_steps(t_on, f, atlas, v)
    # Fotoğraflar dümdüz: basamağın tamamı harmanlamadan. Yanakta 45°'lerin gerçek ton farkı da ölçüye girer.
    for name, keep in (("alin", 0.4), ("yanak", 0.75), ("burun", 0.5)):
        assert len(before[name]) > 20
        worst = np.percentile(before[name], 90)
        assert worst > 4.0 and np.percentile(after[name], 90) < keep * worst, name
    raster = atlas.raster(1024)
    diff = np.abs(t_on - t_off).max(axis=2).reshape(-1)
    tri = f[raster.tri_id]
    for outside in (_regions()["kulak"], v[:, 1] < -0.11):  # yalnız JPEG blok farkı
        assert np.percentile(diff[raster.texel_index[outside[tri].all(axis=1)]], 99) <= 1.0


@needs_flame
def test_goz_kapaginda_yalniz_on_fotografin_gordugu_yer_olculur() -> None:
    """Göz hizasındaki 2 mm'lik kuşağı yalnız 45° görüyor ve tonu 60 açık: ön fotoğrafın gördüğü kapağa yayılmaz.
    Kilit dışında (burun kökü) böyle bir kural yok, orada komşusunun tonunu değiştirir."""
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.orchestrator import _atlas_for
    from app.pipeline.texture.projection import flame_front_lock

    data = load_flame_data()
    v, f = data.v_template.astype(np.float32), data.faces.astype(np.int64)
    atlas = _atlas_for(v, f)
    raster = atlas.raster(1024)
    points = np.einsum("mk,mkd->md", raster.bary, v[f[raster.tri_id]]).astype(np.float32)
    lock = flame_front_lock(points)
    off_band = np.abs(points[:, 1] - 0.028)
    hidden = (off_band < 0.001) & (points[:, 2] > 0.02)
    weights = [np.where(hidden, 0.0, 1.0).astype(np.float32), np.full(len(points), 0.04, np.float32)]
    colors = [FRONT.astype(np.float32), FRONT.astype(np.float32) + 60.0]
    out = level_face(
        v,
        f,
        atlas,
        raster,
        points,
        np.tile(colors[0], (len(points), 1)),
        np.ones(len(points), bool),
        None,
        lock,
        ["front", "left45"],
        weights,
        lambda i, k: np.tile(colors[i], (len(k), 1)),
    )
    shift = np.abs(out - FRONT).max(axis=1)
    near = ~hidden & (off_band < 0.002) & (points[:, 2] > 0.02) & (f[raster.tri_id] < 3931).all(axis=1)
    lid, bridge = near & (lock > 0.9), near & (np.abs(points[:, 0]) < 0.003)
    assert lid.sum() > 100 and bridge.sum() > 20
    assert shift[lid].max() < 4.0  # iki fotoğrafın ağırlıklı ortalaması: 60 · 0,04 / 1,04 = 2,3
    assert np.median(shift[bridge]) > 8.0


@needs_flame
def test_flame_bake_on_fotograf_yoksa_da_duzlenir() -> None:
    pytest.importorskip("open3d")
    _, t_off, f, atlas, v = _flame_bake(front=False, seam_level=False)
    on, t_on, *_ = _flame_bake(front=False, seam_level=True)
    assert on.degraded == []
    before, after = _seam_steps(t_off, f, atlas, v), _seam_steps(t_on, f, atlas, v)
    for name in ("alin", "yanak"):
        assert np.percentile(after[name], 90) < 0.7 * np.percentile(before[name], 90), name


@needs_flame
def test_flame_bake_videonun_tonu_yuze_gecmez() -> None:
    """Video kareleri fotoğraflardan açık ve mavi: yüzün tonu, videosuz dokununkiyle aynı kalmalı."""
    pytest.importorskip("open3d")
    _, plain, f, atlas, v = _flame_bake(seam_level=True)
    _, tinted, *_ = _flame_bake(video=(10, 40, 60), seam_level=True)
    raster = atlas.raster(1024)
    full = face_weight(v) == 1.0
    for name in ("alin", "yanak", "burun"):
        inside = _regions()[name] & full
        sel = raster.texel_index[inside[f[raster.tri_id]].all(axis=1)]
        shift = (tinted - plain).reshape(-1, 3)[sel]
        assert np.abs(np.median(shift, axis=0)).max() < 1.0, name
        assert np.percentile(np.abs(shift).max(axis=1), 90) < 6.0, name


@needs_flame
def test_flame_bake_hata_cok_bantli_sonuca_duser(monkeypatch, caplog) -> None:
    pytest.importorskip("open3d")
    import app.pipeline.texture as tex

    off = _flame_bake(seam_level=False)[0]

    def boom(*args, **kwargs):
        raise RuntimeError("düzleme (sahte)")

    monkeypatch.setattr(tex, "level_face", boom)
    with caplog.at_level(logging.ERROR, logger="app.pipeline.texture"):
        on = _flame_bake(seam_level=True)[0]
    assert on.jpeg == off.jpeg  # akış durmaz, doku eskisi gibi
    assert on.degraded == ["seam_level"] and any("dikiş" in rec.message for rec in caplog.records)
