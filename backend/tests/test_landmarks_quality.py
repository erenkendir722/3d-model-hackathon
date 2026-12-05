"""Fotoğraf kontrolleri (quality.py): sentetik gözlem ve maskeler. Yüz görüntüsü kullanılmaz.

Eşikler FEI/BIWI ölçümleriyle yeniden ayarlanabilir; buradaki durumlar her eşikte açıkça doğru
ya da açıkça yanlış kalacak biçimde seçildi.
"""

import numpy as np
import pytest

from app.pipeline import quality
from app.pipeline.landmarks import FaceObservation, classify_view
from app.pipeline.segmentation import Masks

H = W = 200


def _codes(issues) -> set[str]:
    return {i.code for i in issues}


def _obs(yaw: float = 0.0) -> FaceObservation:
    """Alın halkası (_FOREHEAD_RING) üst bölgede bir elips; diğer noktalar yüz ortasında."""
    pts = np.full((478, 2), 100.0, dtype=np.float32)
    ring = quality._FOREHEAD_RING
    for k, idx in enumerate(ring):
        theta = 2.0 * np.pi * k / len(ring)
        pts[idx] = (100.0 + 40.0 * np.cos(theta), 45.0 + 18.0 * np.sin(theta))
    return FaceObservation(
        landmarks_px=pts,
        landmarks_3d=np.zeros((478, 3), dtype=np.float32),
        yaw=yaw,
        face_bbox=(40.0, 20.0, 160.0, 180.0),
    )


def _box(y1: int, y2: int, x1: int, x2: int) -> np.ndarray:
    m = np.zeros((H, W), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def _masks(**kw) -> Masks:
    """Temiz ön yüz: ten, gözler, dudak ve tek parça burun; gözlük ve saç yok."""
    z = np.zeros((H, W), dtype=bool)
    base = {
        "person": _box(0, H, 30, 170),
        "hair": z.copy(),
        "face_skin": _box(20, 180, 40, 160),
        "nose": _box(85, 125, 85, 115),
        "eye": _box(70, 80, 55, 145),
        "lip": _box(140, 150, 75, 125),
        "eyebrow": z.copy(),
        "eyeglasses": z.copy(),
        "yolo_confs": {1: 0.9},
        "has_yolo": True,
    }
    base.update(kw)
    return Masks(**base)


IMG = np.full((H, W, 3), 128, dtype=np.uint8)


# ------------------------------------------------------------------ poz ve alan


@pytest.mark.parametrize(
    ("slot", "yaw", "expected"),
    [
        ("front", 0.0, set()),
        ("front", 40.0, {"WRONG_POSE"}),
        ("right45", 40.0, set()),
        ("right45", -40.0, {"SWAPPED_SIDES"}),
        ("right45", 0.0, {"WRONG_POSE"}),
        ("left45", -40.0, set()),
        ("left45", 40.0, {"SWAPPED_SIDES"}),
        ("right90", 85.0, set()),
        ("right90", -85.0, {"SWAPPED_SIDES"}),
        ("left90", -85.0, set()),
        ("left90", 0.0, {"WRONG_POSE"}),
        (None, 40.0, set()),
    ],
)
def test_poz_kontrolu(slot, yaw, expected):
    assert _codes(quality._check_pose(slot, yaw)) == expected


@pytest.mark.parametrize(
    ("yaw", "view"),
    [(0.0, "front"), (45.0, "right45"), (-45.0, "left45"), (85.0, "right90"), (-85.0, "left90")],
)
def test_gorunum_siniflama(yaw, view):
    # yaw + = kamera kişinin sağında (docs/conventions.md)
    assert classify_view(yaw) == view


# ------------------------------------------------------------------ engeller (YOLO-seg maskeleri)


def test_temiz_yuz_uyari_yok():
    pytest.importorskip("cv2")
    assert _codes(quality._check_occlusions(IMG, "front", _obs(), _masks())) == set()


def test_gozluk():
    pytest.importorskip("cv2")
    m = _masks(eyeglasses=_box(65, 85, 50, 150), yolo_confs={1: 0.9, 6: 0.8})
    assert "GLASSES" in _codes(quality._check_occlusions(IMG, "front", _obs(), m))


def test_alin_kapali():
    pytest.importorskip("cv2")
    m = _masks(hair=_box(0, 70, 30, 170))
    assert "FOREHEAD_COVERED" in _codes(quality._check_occlusions(IMG, "front", _obs(), m))
    # profile yakın açıda alın poligonu güvenilmez: kontrol atlanır
    assert "FOREHEAD_COVERED" not in _codes(quality._check_occlusions(IMG, "right90", _obs(yaw=80.0), m))


def test_burun_dusuk_guven_kapali():
    pytest.importorskip("cv2")
    m = _masks(yolo_confs={1: 0.1})
    assert "NOSE_OCCLUDED" in _codes(quality._check_occlusions(IMG, "front", _obs(), m))


def test_burun_iki_parca_kapali():
    pytest.importorskip("cv2")
    nose = _box(85, 125, 85, 115)
    nose[100:110, :] = False  # el burnun ortasını kesiyor
    m = _masks(nose=nose)
    assert "NOSE_OCCLUDED" in _codes(quality._check_occlusions(IMG, "front", _obs(), m))


def test_burun_profilde_denetlenmez():
    pytest.importorskip("cv2")
    m = _masks(yolo_confs={1: 0.1})
    assert "NOSE_OCCLUDED" not in _codes(quality._check_occlusions(IMG, "right90", _obs(yaw=80.0), m))


def test_yolo_yoksa_gozluk_ve_burun_denetlenmez():
    pytest.importorskip("cv2")
    m = _masks(has_yolo=False, eyeglasses=_box(65, 85, 50, 150), yolo_confs={1: 0.1, 6: 0.9})
    assert _codes(quality._check_occlusions(IMG, "front", _obs(), m)) & {"GLASSES", "NOSE_OCCLUDED"} == set()


# ------------------------------------------------------------------ profil silüeti yedeği


def _silhouette(nose_side: str | None) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    m = ((xx - 100) ** 2 + (yy - 80) ** 2) <= 50**2  # kafa
    m |= (yy >= 125) & (xx >= 80) & (xx < 120)  # boyun
    if nose_side == "right":
        m |= (yy >= 75) & (yy < 95) & (xx >= 145) & (xx < 170)
    elif nose_side == "left":
        m |= (yy >= 75) & (yy < 95) & (xx >= 30) & (xx < 55)
    return m


def test_profil_siluet_yaw_isareti():
    # burun görüntüde sağa uzanıyorsa kamera kişinin sağındadır: yaw +
    assert quality._estimate_profile_silhouette_yaw(_silhouette("right")) > 60.0
    assert quality._estimate_profile_silhouette_yaw(_silhouette("left")) < -60.0
    assert quality._estimate_profile_silhouette_yaw(_silhouette(None)) is None
    assert quality._estimate_profile_silhouette_yaw(np.zeros((H, W), dtype=bool)) is None
