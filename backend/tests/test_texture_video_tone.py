"""Video → fotoğraf ton eşleme ve doku ön plan maskesi. Sentetik pikseller, yüz verisi yok."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")

from app.pipeline.texture.blending import (
    TONE_MIN_SKIN_PX,
    TONE_SLOPE_RANGE,
    ToneCurve,
    _to_lab,
    _to_rgb,
    apply_tone,
    fit_tone_curve,
)
from app.pipeline.texture.projection import Camera, texture_foreground

RNG = np.random.default_rng(7)


def _pixels(lightness: np.ndarray, a: float, b: float) -> np.ndarray:
    lab = np.stack([lightness, np.full_like(lightness, a), np.full_like(lightness, b)], axis=1)
    return np.clip(_to_rgb(lab), 0, 255).round().astype(np.uint8)


def _hdr_like(photo_l: np.ndarray) -> np.ndarray:
    """HLG videonun SDR gibi okunması: parlak ve sıkışık (prova ölçümü: deri 39/63/72 → 65/83/86).
    Sıkışma eğim sınırının içinde tutulur; sınırın kendisi ayrı testte."""
    return np.clip(80.0 + (photo_l - 62.0) * 0.5, 0, 100)


def _stats(rgb: np.ndarray) -> tuple[np.ndarray, float, float]:
    lab = _to_lab(rgb)
    return np.percentile(lab[:, 0], [10, 50, 90]), float(np.median(lab[:, 1])), float(np.median(lab[:, 2]))


def test_curve_brings_bright_compressed_video_to_photo_distribution() -> None:
    skin_l = np.clip(RNG.normal(62, 12, 20_000), 20, 90)
    hair_l = np.clip(RNG.normal(14, 5, 8_000), 2, 30)
    photo_skin, photo_hair = _pixels(skin_l, 7.0, 11.0), _pixels(hair_l, 2.0, 3.0)
    video_skin, video_hair = _pixels(_hdr_like(skin_l), 8.5, 13.0), _pixels(_hdr_like(hair_l), 2.4, 3.6)

    curve = fit_tone_curve(video_skin, photo_skin, video_hair, photo_hair)
    assert not curve.is_identity

    (p_q, p_a, p_b), (v_q, _, _) = _stats(photo_skin), _stats(video_skin)
    assert abs(v_q[1] - p_q[1]) > 15  # fark gerçekten var
    fixed = apply_tone(video_skin.reshape(-1, 1, 3), curve).reshape(-1, 3)
    f_q, f_a, f_b = _stats(fixed)
    assert np.all(np.abs(f_q - p_q) < 2.0)
    assert abs(f_a - p_a) < 1.0 and abs(f_b - p_b) < 1.0
    hair_fixed = apply_tone(video_hair.reshape(-1, 1, 3), curve).reshape(-1, 3)
    assert abs(_stats(hair_fixed)[0][1] - _stats(photo_hair)[0][1]) < 3.0


def test_curve_is_monotone_and_slope_limited_for_narrow_source() -> None:
    src = _pixels(np.clip(RNG.normal(80, 0.4, 5_000), 0, 100), 15.0, 24.0)  # neredeyse tek ton
    ref = _pixels(np.clip(RNG.normal(60, 12, 5_000), 0, 100), 14.0, 22.0)
    curve = fit_tone_curve(src, ref)
    xs, ys = np.asarray(curve.l_in), np.asarray(curve.l_out)
    assert np.all(np.diff(xs) > 0)
    slopes = np.diff(ys) / np.diff(xs)
    assert np.all(slopes >= TONE_SLOPE_RANGE[0] - 1e-6) and np.all(slopes <= TONE_SLOPE_RANGE[1] + 1e-6)
    assert ys.min() >= 0.0 and ys.max() <= 100.0


def test_identity_when_too_few_pixels_and_apply_returns_input() -> None:
    few = _pixels(np.full(TONE_MIN_SKIN_PX - 1, 60.0), 14.0, 22.0)
    curve = fit_tone_curve(few, few)
    assert curve == ToneCurve() and curve.is_identity
    image = np.zeros((4, 4, 3), np.uint8)
    assert apply_tone(image, curve) is image


# ---------------------------------------------------------------- doku ön plan maskesi


def _masks(h: int = 200, w: int = 160) -> SimpleNamespace:
    person = np.zeros((h, w), bool)
    person[20:, 30:130] = True
    hair = np.zeros_like(person)
    hair[20:50, 30:130] = True
    face = np.zeros_like(person)
    face[50:120, 40:120] = True
    face[75:85, 55:105] = False  # gözlük: yüz derisinin çevrelediği delik (aksesuar sınıfı)
    body = np.zeros_like(person)
    body[120:140, 60:100] = True  # boyun
    return SimpleNamespace(person=person, hair=hair, face_skin=face, mp_face_skin=face, body_skin=body)


def test_foreground_drops_clothes_but_keeps_enclosed_holes() -> None:
    m = _masks()
    fg = texture_foreground(m)
    assert fg is not None and fg.shape == m.person.shape
    assert not fg[140:, :].any()  # alt kenara değen kıyafet dokuya girmez
    assert fg[75:85, 55:105].all()  # gözlük deliği geri doldurulur
    assert fg[20:50, 30:130].all() and fg[120:140, 60:100].all()  # saç ve boyun kalır
    assert not (fg & ~m.person).any()


def test_foreground_falls_back_to_person_without_skin_classes() -> None:
    m = _masks()
    empty = np.zeros_like(m.person)
    bare = SimpleNamespace(person=m.person, hair=empty, face_skin=empty, mp_face_skin=None, body_skin=None)
    assert texture_foreground(bare) is m.person
    assert texture_foreground(SimpleNamespace()) is None


# ---------------------------------------------------------------- bütün doku


def _camera(view: str, az_deg: float, d: float = 0.5, w: int = 600, h: int = 800) -> Camera:
    az = np.radians(az_deg)
    center = np.array([-np.sin(az) * d, 0.0, np.cos(az) * d])
    fwd = -center / np.linalg.norm(center)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(fwd, right), fwd])
    K = np.array([[950.0, 0, w / 2], [0, 950.0, h / 2], [0, 0, 1]])
    return Camera(view, K, R, -R @ center, w, h)


def _portrait(skin_l: float, hair_l: float, a: float, b: float) -> tuple[np.ndarray, SimpleNamespace]:
    """Üstte saç şeridi, altta deri; düz renk (h=800, w=600). Maskeler tüm kareyi kişi sayar."""
    img = np.empty((800, 600, 3), np.uint8)
    img[:] = _pixels(np.array([skin_l]), a, b)[0]
    img[:120] = _pixels(np.array([hair_l]), a * 0.2, b * 0.2)[0]
    hair = np.zeros((800, 600), bool)
    hair[:120] = True
    return img, SimpleNamespace(person=np.ones((800, 600), bool), hair=hair, face_skin=~hair)


def test_bake_matches_video_frames_to_photos() -> None:
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    from app.pipeline.orchestrator import _ellipsoid_head, _placeholder_atlas
    from app.pipeline.texture import bake_texture

    verts, faces = _ellipsoid_head()
    atlas = _placeholder_atlas()
    photo, photo_m = _portrait(62.0, 14.0, 14.0, 22.0)
    video, video_m = _portrait(83.0, 22.0, 16.5, 25.5)
    # İkinci fotoğraf öbür yanda: ölçülen sağ yanağı yalnız video karesi dik görür (fotoğraf baskın gelmesin)
    views = [(_camera("front", 0), photo), (_camera("left45", -45), photo), (_camera("video_0", 70), video)]
    masks = {"front": photo_m, "left45": photo_m, "video_0": video_m}
    target = _to_lab(photo[400:401, 300].astype(np.float32))[0]

    def side_delta(video_tone: bool) -> float:
        told: list = []
        result = bake_texture(
            verts, faces, atlas, views, size=256, masks=masks, video_tone=video_tone, on_tone=told.append
        )
        assert (result.video_tone is not None) == video_tone
        assert len(told) == 1 and told[0] is result.video_tone  # eşleme yoksa None ile haber verilir
        tex = np.asarray(Image.open(io.BytesIO(result.jpeg))).astype(np.float32)
        x, y, z = verts.T
        pred = (x < -0.06) & (np.abs(z) < 0.03) & (np.abs(y) < 0.03)  # kişinin sağ yanağı: video baskın
        av = np.flatnonzero(np.isin(atlas.vmapping, np.flatnonzero(pred)))
        uv = atlas.uvs[av]
        s = tex.shape[0]
        rows, cols = (uv[:, 1] * s).astype(int).clip(0, s - 1), (uv[:, 0] * s).astype(int).clip(0, s - 1)
        return float(np.linalg.norm(_to_lab(np.median(tex[rows, cols], 0)[None]) - target))

    before, after = side_delta(False), side_delta(True)
    assert before > 6  # video karesi yanağı parlatıyor
    assert after < 0.35 * before


def test_bake_without_video_views_skips_tone() -> None:
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    from app.pipeline.orchestrator import _ellipsoid_head, _placeholder_atlas
    from app.pipeline.texture import bake_texture

    verts, faces = _ellipsoid_head()
    photo, photo_m = _portrait(62.0, 14.0, 14.0, 22.0)
    result = bake_texture(
        verts,
        faces,
        _placeholder_atlas(),
        [(_camera("front", 0), photo)],
        size=128,
        masks={"front": photo_m},
        video_tone=True,
    )
    assert result.video_tone is None
