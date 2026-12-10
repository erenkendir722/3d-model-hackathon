"""Ayrıntı dengeleme (texture/detail.py): yumuşak fotoğrafın ince bantları ön fotoğrafa göre yükseltilir.

Sentetik UV haritaları; yüz verisi yok.
"""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.pipeline.texture import detail
from app.pipeline.texture.multiband import multiband_blend
from app.pipeline.texture.projection import Camera

SIZE = 128


def _cam(name: str) -> Camera:
    return Camera(name, np.eye(3), np.eye(3), np.zeros(3), 10, 10)


def _scene(blur_sigma: dict[str, float], names: tuple[str, ...] = ("front", "left45", "right45")):
    """Bütün atlas texel; her görünüm aynı gürültü dokusunu görür (seçilenler bulanık). Ön her yerde, yan
    görünümler atlasın kendi yarısında ve ortadaki şeritte ön görünümle aynı ağırlıkla görür."""
    rng = np.random.default_rng(0)
    base = rng.normal(128, 25, (SIZE, SIZE, 3)).astype(np.float32)
    texel_index = np.arange(SIZE * SIZE)
    cols = texel_index % SIZE
    images = {}
    for n in names:
        s = blur_sigma.get(n, 0.0)
        images[n] = cv2.GaussianBlur(base, (0, 0), s) if s > 0 else base
    weights = []
    for n in names:
        if n == "front":
            weights.append(np.full(SIZE * SIZE, 0.5, np.float32))
        elif "left" in n or n.startswith("video_"):
            weights.append(np.where(cols < SIZE * 0.6, 0.5, 0.0).astype(np.float32))
        else:
            weights.append(np.where(cols > SIZE * 0.4, 0.5, 0.0).astype(np.float32))
    flat = {n: img.reshape(-1, 3) for n, img in images.items()}

    def colors_of(v: int, seen: np.ndarray) -> np.ndarray:
        return flat[names[v]][texel_index[seen]]

    views = [(_cam(n), np.zeros((10, 10, 3), np.uint8)) for n in names]
    return texel_index, views, weights, colors_of


def _high_pass(colors: np.ndarray) -> float:
    img = colors.reshape(SIZE, SIZE, 3)
    return float(np.abs(img - cv2.GaussianBlur(img, (0, 0), 1.0)).mean())


def test_yumusak_fotograf_sinirli_kazanc_alir() -> None:
    texel_index, views, weights, colors_of = _scene({"left45": 1.0})
    gains = detail.detail_gains(texel_index, SIZE, views, weights, colors_of, None, 5)
    assert gains is not None
    front, left, right = gains
    np.testing.assert_allclose(front, 1.0)  # referans ve aynı netlikte olan görünüm değişmez
    np.testing.assert_allclose(right, 1.0)
    assert left[0] >= left[1] > 1.05  # bulanıklık en ince bantta en büyük
    assert (left <= detail.DETAIL_GAIN_MAX).all()


def test_net_fotograf_zayiflatilmaz_otekiler_ona_cekilir() -> None:
    texel_index, views, weights, colors_of = _scene({"front": 0.8})
    gains = detail.detail_gains(texel_index, SIZE, views, weights, colors_of, None, 5)
    assert gains is not None
    front, left, right = gains
    assert front[0] > 1.1  # ön (referans) daha yumuşak: yan görünümlerin düzeyine çekilir
    for side in (left, right):  # net olanlar zayıflatılmaz; aralarındaki küçük ölçü farkı büyük kazanç yapmaz
        assert (side >= 1.0).all() and (side < 1.1).all()


def test_video_ve_on_gorunumsuz_durum_dengelenmez() -> None:
    names = ("front", "video_1", "right45")
    texel_index, views, weights, colors_of = _scene({"video_1": 1.5}, names)
    gains = detail.detail_gains(texel_index, SIZE, views, weights, colors_of, None, 5)
    assert gains is not None
    np.testing.assert_allclose(gains[1], 1.0)  # video karesi yükseltilmez
    np.testing.assert_allclose(gains[2], 1.0)
    names = ("left45", "right45")
    texel_index, views, weights, colors_of = _scene({"left45": 1.0}, names)
    assert detail.detail_gains(texel_index, SIZE, views, weights, colors_of, None, 5) is None


def test_on_kilidi_olcuye_girmez() -> None:
    texel_index, views, weights, colors_of = _scene({"left45": 1.0})
    lock = np.ones(len(texel_index), np.float32)  # her yer kilitli: eşleşik texel yok
    assert detail.detail_gains(texel_index, SIZE, views, weights, colors_of, lock, 5) is None


def test_kazanc_bir_iken_harmanlama_ayni_kazanc_ince_bandi_buyutur() -> None:
    texel_index, _views, weights, colors_of = _scene({"left45": 1.0})
    plain, _ = multiband_blend(texel_index, SIZE, weights, colors_of)
    ones = [np.ones(2, np.float32) for _ in weights]
    same, _ = multiband_blend(texel_index, SIZE, weights, colors_of, band_gain=ones)
    np.testing.assert_allclose(same, plain, atol=1e-4)
    boost = [np.array([1.5, 1.5], np.float32) for _ in weights]
    sharp, _ = multiband_blend(texel_index, SIZE, weights, colors_of, band_gain=boost)
    assert _high_pass(sharp) > 1.2 * _high_pass(plain)
    assert abs(float(sharp.mean()) - float(plain.mean())) < 0.5  # ton değişmez, yalnız ayrıntı
