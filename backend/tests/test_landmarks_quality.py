"""Fotoğraf kontrolleri (quality.py): sentetik gözlem ve maskeler. Yüz görüntüsü kullanılmaz.

Eşikler FEI/BIWI ölçümleriyle yeniden ayarlanabilir; buradaki durumlar her eşikte açıkça doğru
ya da açıkça yanlış kalacak biçimde seçildi.
"""

from types import SimpleNamespace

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
        # MediaPipe profili küçük okur (FEI 90° medyanı 50): 40° üstü profil sayılır
        ("right90", 50.0, set()),
        ("left90", -45.0, set()),
        ("right90", 35.0, {"WRONG_POSE"}),
        ("left90", 50.0, {"SWAPPED_SIDES"}),
        ("right45", 17.0, set()),
        ("left45", -10.0, {"WRONG_POSE"}),
        (None, 40.0, set()),
    ],
)
def test_poz_kontrolu(slot, yaw, expected):
    assert _codes(quality._check_pose(slot, yaw)) == expected


@pytest.mark.parametrize(
    ("yaw", "view"),
    [
        (0.0, "front"),
        (45.0, "right45"),
        (-45.0, "left45"),
        (51.0, "right90"),
        (-51.0, "left90"),
        (85.0, "right90"),
        (-85.0, "left90"),
    ],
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


# ------------------------------------------------------------------ YOLO-pose profil yedeği


class _Arr:
    """torch tensörünün .cpu().numpy() zincirini taklit eder."""

    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def argmax(self):
        return int(self.a.argmax())

    def __getitem__(self, i):
        return _Arr(self.a[i])

    def __gt__(self, other):
        return _Arr(self.a > other)

    def sum(self):
        return float(self.a.sum())

    def __len__(self):
        return len(self.a)


class _Boxes:
    def __init__(self):
        self.conf = _Arr([0.95])
        self.xyxy = _Arr([[40.0, 30.0, 170.0, 190.0]])

    def __len__(self):
        return 1


def _fake_pose_model(nose_to_right: bool):
    """18 nokta: burun kökü (0) ve menton (17) x=100'de; burun ucu (4) sağa ya da sola çıkık."""
    from types import SimpleNamespace

    kxy = np.tile(np.array([[100.0, 100.0]], dtype=np.float32), (18, 1))
    kxy[:, 1] = np.linspace(50, 180, 18)
    kxy[4, 0] = 130.0 if nose_to_right else 70.0
    res = SimpleNamespace(keypoints=SimpleNamespace(xy=_Arr(kxy[None])), boxes=_Boxes())
    return SimpleNamespace(predict=lambda *a, **k: [res])


@pytest.mark.parametrize("nose_to_right, yaw_sign", [(True, 1.0), (False, -1.0)])
def test_yolo_pose_yedegi_uzak_taraf_gecersiz(monkeypatch, nose_to_right, yaw_sign):
    from app.pipeline import landmarks

    model = _fake_pose_model(nose_to_right)
    monkeypatch.setattr(landmarks, "_get_yolo_pose", lambda: model)
    ob = landmarks.detect_pose_fallback(np.zeros((200, 200, 3), dtype=np.uint8))
    assert ob is not None and ob.source == "yolo_pose"
    assert np.sign(ob.yaw) == yaw_sign
    near, far = (
        (landmarks.POSE_PERSON_RIGHT_MP, landmarks.POSE_PERSON_LEFT_MP)
        if yaw_sign > 0
        else (landmarks.POSE_PERSON_LEFT_MP, landmarks.POSE_PERSON_RIGHT_MP)
    )
    assert ob.valid[list(near)].all() and not ob.valid[list(far)].any()
    assert np.isnan(ob.landmarks_px[list(far)]).all()
    # Orta hat noktaları (nasion, pronasale, subnasale, menton) her zaman geçerli
    assert ob.valid[[168, 4, 2, 152]].all()
    assert int(ob.valid.sum()) == len(landmarks.POSE_MP_INDICES) - len(far)


@pytest.mark.parametrize("slot, yaw, swapped", [("right90", 80.0, False), ("left90", 80.0, True)])
def test_profilde_yolo_pose_yedegi_aciyi_verir(monkeypatch, slot, yaw, swapped):
    """MediaPipe profilde yüz bulamazsa YOLO-pose burun yönü kullanılır; NaN noktalarla göz/alın denetimi yok."""
    from app.pipeline import landmarks

    ob = _obs(yaw=yaw)
    ob.source = "yolo_pose"
    ob.landmarks_px[:] = np.nan
    monkeypatch.setattr(quality, "detect", lambda rgb: None)
    monkeypatch.setattr(quality, "detect_pose_fallback", lambda rgb: ob)
    rep = quality.evaluate(np.zeros((H, W, 3), dtype=np.uint8), slot=slot)
    assert rep.yaw == yaw
    assert ("SWAPPED_SIDES" in _codes(rep.issues)) is swapped
    assert "FACE_NOT_FOUND" not in _codes(rep.issues)
    assert landmarks.classify_view(yaw) == rep.detected_view


def test_yuz_hic_bulunamazsa_uyari(monkeypatch):
    monkeypatch.setattr(quality, "detect", lambda rgb: None)
    monkeypatch.setattr(quality, "detect_pose_fallback", lambda rgb: None)
    rep = quality.evaluate(np.zeros((H, W, 3), dtype=np.uint8), slot="right90")
    assert _codes(rep.issues) == {"FACE_NOT_FOUND"}


@pytest.mark.parametrize(
    ("img_h", "bbox_h", "small"),
    [(1600, 430.0, False), (1600, 330.0, True), (480, 184.0, False), (440, 113.0, True)],
)
def test_yuz_kucuk_orana_ve_piksele_bakar(monkeypatch, img_h, bbox_h, small):
    """Takım telefon fotoğrafı (%27) uyarmaz; %21 ya da 150 px altı yüz uyarır."""
    pytest.importorskip("cv2")  # evaluate bulanıklık/ışık denetiminde cv2 kullanır
    monkeypatch.setattr(quality, "get_settings", lambda: SimpleNamespace(enable_classifiers=False))
    ob = _obs()
    ob.face_bbox = (10.0, 10.0, 10.0 + 0.8 * bbox_h, 10.0 + bbox_h)
    rep = quality.evaluate(np.full((img_h, 400, 3), 128, dtype=np.uint8), slot="front", observation=ob)
    assert ("FACE_TOO_SMALL" in _codes(rep.issues)) is small


@pytest.mark.parametrize(("slot", "used"), [("front", False), ("right45", False), ("right90", True), (None, True)])
def test_yolo_pose_yedegi_yalniz_profilde(monkeypatch, slot, used):
    from app.pipeline import landmarks

    sentinel = object()
    monkeypatch.setattr(landmarks, "detect", lambda rgb: None)
    monkeypatch.setattr(landmarks, "detect_pose_fallback", lambda rgb: sentinel)
    assert (landmarks.detect_with_fallback(IMG, slot) is sentinel) is used
