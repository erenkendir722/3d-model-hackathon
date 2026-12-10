"""Çok bantlı harmanlama (texture/multiband.py): sentetik UV haritalarıyla. Yüz verisi yok."""

import logging
import time
import tracemalloc

import numpy as np
import pytest

pytest.importorskip("cv2")

from app.pipeline.texture.blending import push_pull
from app.pipeline.texture.multiband import (
    _push_pull,
    blend_or_none,
    default_levels,
    dominant_view,
    lock_levels,
    multiband_blend,
    seam_jump,
    texel_map,
    weight_change,
)


def _disc(size: int, radius: float = 0.45) -> np.ndarray:
    """Mesh'e düşen texel'ler: merkezde bir disk (dışı UV boşluğu)."""
    yy, xx = np.mgrid[0:size, 0:size]
    return np.flatnonzero((((xx - size / 2) ** 2 + (yy - size / 2) ** 2) < (radius * size) ** 2).ravel())


def _full(size: int) -> np.ndarray:
    return np.arange(size * size)


def _colors_of(images: list[np.ndarray], texel_index: np.ndarray):
    flat = [img.reshape(-1, 3).astype(np.float32) for img in images]
    return lambda v, seen: flat[v][texel_index[seen]]


def _v1(texel_index: np.ndarray, weights: list[np.ndarray], images: list[np.ndarray]) -> np.ndarray:
    """bake_texture'daki v1 ağırlıklı ortalamanın eşi."""
    colors_of = _colors_of(images, texel_index)
    acc = np.zeros((len(texel_index), 3), np.float32)
    wsum = np.zeros(len(texel_index), np.float32)
    for v, w in enumerate(weights):
        seen = w > 0
        acc[seen] += colors_of(v, seen) * w[seen, None]
        wsum += w
    out = np.zeros_like(acc)
    covered = wsum > 1e-6
    out[covered] = acc[covered] / wsum[covered, None]
    return out


def _hf(img: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Yüksek frekans: görüntü − Gauss bulanığı (texel başına RGB büyüklüğü)."""
    import cv2

    return np.linalg.norm(img - cv2.GaussianBlur(img, (0, 0), sigma), axis=-1)


def _stripes(size: int, period: int, amplitude: float) -> np.ndarray:
    xx = np.mgrid[0:size, 0:size][1]
    s = amplitude * np.sign(np.sin(2 * np.pi * (xx + 0.5) / period))
    return np.repeat(s[..., None], 3, axis=2).astype(np.float32)


# ---------------------------------------------------------------- temel


def test_levels_scale_with_texture_size():
    assert default_levels(2048) == 5 and default_levels(1024) == 4 and default_levels(512) == 3
    assert lock_levels(5) == 5 and lock_levels(1) == 1  # artık dışındaki tüm bantlar


def test_push_pull_matches_v1_push_pull():
    rng = np.random.default_rng(1)
    color = rng.uniform(0, 255, (256, 256, 3)).astype(np.float32)
    known = rng.random((256, 256)) < 0.3
    known[100:180, 40:200] = False  # büyük boşluk
    np.testing.assert_allclose(_push_pull(color, known), push_pull(color, known), atol=1e-3)


def test_single_view_equals_v1():
    size = 256
    rng = np.random.default_rng(2)
    ti = _disc(size)
    image = rng.uniform(0, 255, (size, size, 3)).astype(np.float32)
    w = rng.uniform(0.05, 1.0, len(ti)).astype(np.float32)
    w[: len(ti) // 4] = 0.0  # görülmeyen bir kesim de olsun
    out, covered = multiband_blend(ti, size, [w], _colors_of([image], ti))
    v1 = _v1(ti, [w], [image])
    assert covered.sum() == (w > 0).sum()
    np.testing.assert_allclose(out[covered], v1[covered], atol=1e-2)


# ---------------------------------------------------------------- dikiş


@pytest.mark.parametrize("ramp_px", [0, 8])
def test_brightness_seam_gradient_lower_than_v1(ramp_px):
    """Farklı parlaklıkta iki görünüm, baskınlığın değiştiği dar bantta: dikiş sıçraması v1'den düşük."""
    size = 512
    rng = np.random.default_rng(3)
    ti = _full(size)
    detail = rng.normal(0, 6, (size, size, 3)).astype(np.float32)  # ortak doku ayrıntısı (gözenek gibi)
    dark, bright = 100 + detail, 160 + detail
    x = np.mgrid[0:size, 0:size][1].ravel().astype(np.float32)
    mid = size / 2
    if ramp_px:
        w_bright = np.clip((x - mid) / ramp_px + 0.5, 0, 1).astype(np.float32)
    else:
        w_bright = (x >= mid).astype(np.float32)
    weights = [1.0 - w_bright, w_bright]

    mb, _ = multiband_blend(ti, size, weights, _colors_of([dark, bright], ti))
    v1 = _v1(ti, weights, [dark, bright])
    label = texel_map(ti, size, dominant_view(weights), -1)
    change = weight_change(ti, size, weights)
    j_mb = seam_jump(texel_map(ti, size, mb), label, change)
    j_v1 = seam_jump(texel_map(ti, size, v1), label, change)
    if ramp_px == 0:  # sert geçiş: ağırlık tek texel'de bir görünümden ötekine geçer (L1 = 2)
        assert j_v1["abrupt_pairs"] == size and float(change[0].max()) == pytest.approx(2.0)
        assert j_mb["abrupt"] < 0.5 * j_v1["abrupt"], (j_mb, j_v1)
    else:  # 8 texel'lik rampada adım başına L1 = 0,25: ani geçiş sayılmaz
        assert j_v1["abrupt_pairs"] == 0
    assert j_mb["seam_pairs"] > 0
    # Dikişin dokunun kendi gradyanını aşan kısmı (ortak ayrıntı gürültüsü iki tarafta da var)
    excess_mb = j_mb["seam"] - j_mb["interior"]
    excess_v1 = j_v1["seam"] - j_v1["interior"]
    assert excess_mb < 0.5 * excess_v1, (j_mb, j_v1)

    # Satır boyunca en büyük ortalama sıçrama (gradyan) da düşük
    def max_step(t):
        prof = texel_map(ti, size, t).mean(axis=(0, 2))
        return float(np.abs(np.diff(prof)).max())

    assert max_step(mb) < 0.5 * max_step(v1)

    # Dikişten uzakta her görünüm kendi rengini korur (her şey ortalamaya yıkanmaz)
    img_mb = texel_map(ti, size, mb)
    assert abs(img_mb[:, :96].mean() - dark[:, :96].mean()) < 1.0
    assert abs(img_mb[:, -96:].mean() - bright[:, -96:].mean()) < 1.0
    # Ayrıntı (yüksek frekans) korunur: bulanıklaşma yok
    assert _hf(img_mb)[:, :96].mean() > 0.9 * _hf(dark)[:, :96].mean()


# ---------------------------------------------------------------- sıfır ağırlık


def test_zero_weight_view_contributes_nothing():
    size = 256
    rng = np.random.default_rng(4)
    ti = _disc(size)
    a = rng.uniform(80, 120, (size, size, 3)).astype(np.float32)
    b = rng.uniform(140, 180, (size, size, 3)).astype(np.float32)
    noise = (128 + _stripes(size, 2, 120)).astype(np.float32)  # en yüksek frekans, aşırı genlik
    x = np.mgrid[0:size, 0:size][1].ravel()[ti].astype(np.float32)
    wa = np.clip(1 - x / size, 0, 1).astype(np.float32)
    wb = np.clip(x / size, 0, 1).astype(np.float32)
    zero = np.zeros(len(ti), np.float32)

    two, _ = multiband_blend(ti, size, [wa, wb], _colors_of([a, b], ti))
    three, _ = multiband_blend(ti, size, [wa, zero, wb], _colors_of([a, noise, b], ti))
    np.testing.assert_allclose(three, two, atol=1e-4)


def test_zero_weight_region_gets_no_high_frequency():
    """Görünüm B sol yarıda ağırlıksız: oradaki çizgileri (2–8 texel) sol yarıya sızmaz."""
    size = 512
    ti = _full(size)
    a = np.full((size, size, 3), 100.0, np.float32)
    b = (100.0 + _stripes(size, 4, 30) + _stripes(size, 8, 30)).astype(np.float32)
    x = np.mgrid[0:size, 0:size][1].ravel()
    wa = np.ones(len(ti), np.float32)
    wb = (x >= size // 2).astype(np.float32)

    out, _ = multiband_blend(ti, size, [wa, wb], _colors_of([a, b], ti))
    img = texel_map(ti, size, out)
    margin = 48  # ince seviyelerin ağırlık bulanıklığı (2^3 · çekirdek) için pay
    assert np.abs(img[:, : size // 2 - margin] - 100.0).max() < 0.5
    assert _hf(img)[:, size // 2 + margin :].mean() > 5.0  # sağda B'nin çizgileri gerçekten var


# ---------------------------------------------------------------- ön kilit


def _lock_case(size: int, front_boost: bool):
    ti = _full(size)
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - size / 2, yy - size / 2).ravel()
    lock = np.clip((90 - r) / 10, 0, 1).astype(np.float32)  # yumuşak kenarlı kilit diski (göz/dudak gibi)
    front = np.full((size, size, 3), 120.0, np.float32)
    side = (140.0 + _stripes(size, 4, 40)).astype(np.float32)  # yan görünüm: parlak + ince ayrıntı
    if front_boost:  # Ayhan'ın ön kilidi (projection.view_weights): ön ×(1 + 5·kilit), yan ×(1 − 0,96·kilit)
        w_front = (1 + 5 * lock).astype(np.float32)
        w_side = (1 - 0.96 * lock).astype(np.float32)
    else:
        w_front = np.ones(len(ti), np.float32)
        w_side = np.ones(len(ti), np.float32)
    return ti, lock, [w_front, w_side], [front, side], r.reshape(size, size)


@pytest.mark.parametrize("front_boost", [False, True])
def test_lock_region_high_frequency_only_from_front(front_boost):
    size = 512
    ti, lock, weights, images, r = _lock_case(size, front_boost)
    colors_of = _colors_of(images, ti)
    inside = r < 60  # kilidin tam olduğu bölge, kenardan ~20 texel içeride

    locked, _ = multiband_blend(ti, size, weights, colors_of, lock=lock, lock_view=0)
    free, _ = multiband_blend(ti, size, weights, colors_of)
    hf_locked = _hf(texel_map(ti, size, locked))[inside].mean()
    hf_free = _hf(texel_map(ti, size, free))[inside].mean()
    assert hf_locked < 0.5, hf_locked  # ön görünüm düz: kilit içinde ince ayrıntı yalnız önden
    if not front_boost:
        assert hf_free > 5.0, hf_free  # kilitsiz aynı durumda yan görünümün çizgileri görünür


def test_lock_ignored_where_front_does_not_see():
    """Ön görünüm görmüyorsa kilit uygulanmaz: o texel'ler yan görünümden gelir, boş kalmaz."""
    size = 256
    ti = _full(size)
    front = np.full((size, size, 3), 50.0, np.float32)
    side = np.full((size, size, 3), 200.0, np.float32)
    w_front = np.zeros(len(ti), np.float32)
    w_side = np.ones(len(ti), np.float32)
    lock = np.ones(len(ti), np.float32)
    out, covered = multiband_blend(
        ti, size, [w_front, w_side], _colors_of([front, side], ti), lock=lock, lock_view=0
    )
    assert covered.all()
    np.testing.assert_allclose(out, 200.0, atol=1e-3)


# ---------------------------------------------------------------- hata → v1


def test_failure_returns_none_and_warns(caplog):
    size = 64
    ti = _full(size)
    w = np.ones(len(ti), np.float32)

    def broken(v, seen):
        raise RuntimeError("bozuk görünüm")

    with caplog.at_level(logging.WARNING, logger="app.pipeline.texture.multiband"):
        assert blend_or_none(ti, size, [w], broken) is None
    assert any("v1" in rec.message for rec in caplog.records)
    assert blend_or_none(ti, size, [], broken) is None  # görünüm yok
    assert blend_or_none(ti, size, [np.zeros(len(ti), np.float32)], broken) is None  # hiçbir şey görülmüyor


# ---------------------------------------------------------------- süre ve bellek


def _peak_mb(size: int, n_views: int) -> tuple[float, float]:
    rng = np.random.default_rng(5)
    ti = _disc(size)
    x = np.mgrid[0:size, 0:size][1].ravel()[ti].astype(np.float32)
    images = [rng.uniform(0, 255, (size, size, 3)).astype(np.float32) for _ in range(n_views)]
    weights = [
        np.clip(1 - np.abs(x - size * (v + 0.5) / n_views) / (size / n_views), 0, 1).astype(np.float32)
        for v in range(n_views)
    ]
    colors_of = _colors_of(images, ti)
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        multiband_blend(ti, size, weights, colors_of)
        seconds = time.perf_counter() - t0
        peak = tracemalloc.get_traced_memory()[1] / 2**20
    finally:
        tracemalloc.stop()
    return seconds, peak


def test_memory_independent_of_view_count_and_time_bounded():
    """Videoyla ~17 görünüm: bellek görünüm sayısıyla büyümez (seviye bazında birikimli toplam)."""
    size = 1024
    _t3, peak3 = _peak_mb(size, 3)
    t17, peak17 = _peak_mb(size, 17)
    assert peak17 < peak3 * 1.15 + 8, (peak3, peak17)
    # 1024²: birikim ~16 MB + tek görünümün geçici haritaları; görünüm başına 12 MB tutulsaydı ≥ 200 MB olurdu
    assert peak17 < 120, peak17
    # Süre yalnız bilgi içindir (hız bütçesi yok); kaçak bir döngüyü yakalamak için cömert üst sınır
    assert t17 < 30.0, t17


# ---------------------------------------------------------------- bake_texture çağrısı (gerçek izdüşüm)


def _scene(size: int = 256):
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    from app.pipeline.export import vertex_normals
    from app.pipeline.orchestrator import _ellipsoid_head, _placeholder_atlas
    from app.pipeline.texture.projection import Camera, Visibility, texel_surface, view_weights

    def camera(view: str, az_deg: float, w: int = 300, h: int = 400) -> Camera:
        az = np.radians(az_deg)
        center = np.array([-np.sin(az) * 0.5, 0.0, np.cos(az) * 0.5])
        fwd = -center / np.linalg.norm(center)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        R = np.stack([right, np.cross(fwd, right), fwd])
        K = np.array([[475.0, 0, w / 2], [0, 475.0, h / 2], [0, 0, 1]])
        return Camera(view, K, R, -R @ center, w, h)

    rng = np.random.default_rng(6)
    views = [
        (camera(v, a), np.clip(rng.normal(gray, 6, (400, 300, 3)), 0, 255).astype(np.uint8))
        for v, a, gray in (("front", 0, 120), ("right45", 45, 90), ("left45", -45, 160))
    ]
    verts, faces = _ellipsoid_head()
    raster = _placeholder_atlas().raster(size)
    points, normals = texel_surface(verts, faces, vertex_normals(verts, faces), raster.tri_id, raster.bary)
    vis = Visibility(verts, faces)
    weights, pixels = zip(*[view_weights(points, normals, cam, vis) for cam, _ in views], strict=True)
    return raster, views, list(weights), list(pixels)


def test_blend_views_with_projection_logs_seam(caplog):
    from app.pipeline.texture.blending import ColorCorrection
    from app.pipeline.texture.multiband import blend_views

    size = 256
    raster, views, weights, pixels = _scene(size)
    v1 = np.full((len(raster.texel_index), 3), 120.0, np.float32)
    with caplog.at_level(logging.INFO, logger="app.pipeline.texture.multiband"):
        plain = blend_views(raster.texel_index, size, views, weights, pixels, {}, v1=v1)
    assert plain is not None and plain.shape == (len(raster.texel_index), 3)
    assert any("dikiş" in rec.message for rec in caplog.records)

    # Eşitleme düzeltmesi renklere uygulanır: sağ görünüm aydınlatılınca onun baskın olduğu texel'ler aydınlanır
    brighter = blend_views(
        raster.texel_index, size, views, weights, pixels, {"right45": ColorCorrection(l_gain=1.3)}
    )
    assert brighter is not None
    right_dominant = dominant_view(weights) == 1
    assert brighter[right_dominant].mean() > plain[right_dominant].mean() + 5


def test_blend_views_failure_falls_back_to_none(caplog):
    from app.pipeline.texture.multiband import blend_views

    size = 128
    raster, views, weights, pixels = _scene(size)
    pixels[1] = pixels[1][:10]  # bozuk girdi: örnekleme patlar
    with caplog.at_level(logging.WARNING, logger="app.pipeline.texture.multiband"):
        assert blend_views(raster.texel_index, size, views, weights, pixels, {}) is None
    assert any("v1" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------- bake_texture entegrasyonu


def _bake_views(n: int):
    scene = _scene(64)  # yalnız kameralar ve görüntüler için
    return scene[1][:n]


def _bake(views, multiband: bool, size: int = 256):
    from app.pipeline.orchestrator import _ellipsoid_head, _placeholder_atlas
    from app.pipeline.texture import bake_texture

    verts, faces = _ellipsoid_head()
    return bake_texture(verts, faces, _placeholder_atlas(), views, size, equalize=False, multiband=multiband)


def test_bake_texture_multiband_flag():
    views = _bake_views(3)
    off = _bake(views, multiband=False)
    on = _bake(views, multiband=True)
    assert "multiband" in on.timings and "multiband" not in off.timings
    assert on.coverage == off.coverage and on.unseen == off.unseen
    assert on.jpeg != off.jpeg  # gerçekten farklı harmanlandı
    assert on.degraded == [] and off.degraded == []  # atlanan adım yok: TEXTURE_DEGRADED uyarısı çıkmaz


def test_bake_texture_single_view_identical():
    views = _bake_views(1)
    assert _bake(views, multiband=True).jpeg == _bake(views, multiband=False).jpeg


def test_bake_texture_multiband_failure_falls_back_to_v1(monkeypatch, caplog):
    from app.pipeline.texture import multiband as mb

    views = _bake_views(3)
    off = _bake(views, multiband=False)

    def boom(*args, **kwargs):
        raise MemoryError("yetersiz bellek (sahte)")

    monkeypatch.setattr(mb, "multiband_blend", boom)
    with caplog.at_level(logging.WARNING, logger="app.pipeline.texture.multiband"):
        on = _bake(views, multiband=True)
    assert on.jpeg == off.jpeg  # v1 sonucu aynen
    assert any("v1" in rec.message for rec in caplog.records)
    assert on.degraded == ["multiband"]  # sessiz kalmaz: orkestratör TEXTURE_DEGRADED uyarısı verir


def test_bake_texture_computes_v1_only_when_needed(monkeypatch, caplog):
    """v1 yalnız yedek: çok bantlı harmanlama başarılıysa hesaplanmaz; DEBUG günlükte dikiş ölçüsü için hesaplanır."""
    import app.pipeline.texture as tex

    calls = []
    original = tex._blend_v1

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(tex, "_blend_v1", counting)
    views = _bake_views(3)
    with caplog.at_level(logging.INFO, logger="app.pipeline"):
        _bake(views, multiband=True)
    assert calls == [] and not any("dikiş" in rec.message for rec in caplog.records)
    _bake(views, multiband=False)
    assert calls == [1]
    calls.clear()
    with caplog.at_level(logging.DEBUG, logger="app.pipeline"):
        _bake(views, multiband=True)
    assert calls == [1] and any("dikiş" in rec.message for rec in caplog.records)


def test_bake_texture_region_failure_only_skips_rules(monkeypatch, caplog):
    """FLAME bölge kuralı hata verirse doku yine çok bantlı çıkar (ön izdüşüme düşmez); ön kilit de çalışır."""
    import app.pipeline.texture as tex
    from app.pipeline.orchestrator import _ellipsoid_head, _placeholder_atlas

    views = _bake_views(3)
    verts, faces = _ellipsoid_head()
    monkeypatch.setattr(tex, "FLAME_VERTEX_COUNT", len(verts))  # yer tutucuyu FLAME say: kilit + bölge yolu

    def boom(*args, **kwargs):
        raise RuntimeError("bölge (sahte)")

    monkeypatch.setattr(tex, "_flame_texel_regions", boom)
    with caplog.at_level(logging.ERROR, logger="app.pipeline.texture"):
        result = tex.bake_texture(
            verts, faces, _placeholder_atlas(), views, 256, equalize=True, multiband=True
        )
    assert result.jpeg and "multiband" in result.timings and "regions" not in result.timings
    assert any("bölge" in rec.message for rec in caplog.records)
    assert result.degraded == ["regions"]
