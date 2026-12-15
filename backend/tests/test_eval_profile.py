"""Profil biçimi (eval/profile.py): yapay bir profil silüetinde çene açısı ve burun bölümleri.

Yüz görüntüsü kullanılmaz. Silüet, noktaları bilinen düzgün bir yüz hattından (kübik eğri) çizilir; "model"
aynı hattın bir bölgesi kaydırılmış hâlidir. Uçtan uca ölçüm (FLAME, kamera) test_eval_likeness.py'dedir.
"""

import numpy as np
import pytest

from app.eval import profile

PX_PER_MM = 8.0
ORIGIN = (1300.0, 600.0)  # (u, v) = (0, 0) mm'nin görüntüdeki pikseli (yüz sağa bakarken)
SIZE = (1800, 2000)  # (yükseklik, genişlik)
# Yüz hattı, alından boyuna (u öne +, v aşağı +; mm)
FRONT = {
    "top": (-6.0, -60.0),
    "forehead": (-2.0, -40.0),
    "glabella": (2.0, -15.0),
    "nasion": (-3.0, 0.0),
    "rhinion": (6.0, 18.0),
    "supratip": (12.0, 32.0),
    "pronasale": (17.0, 40.0),
    "infratip": (14.0, 46.0),
    "columella_point": (8.0, 49.0),
    "subnasale": (0.0, 52.0),
    "lip_mid": (2.0, 58.0),
    "labrale_superius": (4.0, 63.0),
    "stomion": (1.0, 68.0),
    "labrale_inferius": (3.0, 73.0),
    "lower_lip": (0.0, 79.0),
    "sulcus": (-5.0, 85.0),
    "pogonion": (-1.0, 96.0),
    "chin": (-8.0, 106.0),
    "submental": (-25.0, 110.0),
    "neck": (-40.0, 115.0),
    "neck_low": (-45.0, 140.0),
}
CHIN_FORWARD = {"sulcus": 0.5, "pogonion": 1.0, "chin": 1.0, "submental": 0.6}
TIP_FORWARD = {"pronasale": 1.0, "infratip": 0.8, "supratip": 0.4}


def _to_px(u_mm: np.ndarray, v_mm: np.ndarray, face_right: bool) -> np.ndarray:
    x = np.asarray(u_mm) * PX_PER_MM + ORIGIN[0]
    if not face_right:
        x = SIZE[1] - 1 - x
    return np.stack([x, np.asarray(v_mm) * PX_PER_MM + ORIGIN[1]], axis=-1)


def _mask(front: dict[str, tuple[float, float]], face_right: bool = True) -> np.ndarray:
    import cv2
    from scipy.interpolate import CubicSpline

    pts = np.array(list(front.values()))
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    curve = CubicSpline(arc, pts, axis=0)(np.linspace(0.0, arc[-1], 2000))
    outline = np.vstack([curve, [[-160.0, 140.0], [-160.0, -60.0]]])  # kafanın arkası
    poly = _to_px(outline[:, 0], outline[:, 1], face_right)
    mask = np.zeros(SIZE, np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    return mask.astype(bool)


def _points(names: tuple[str, ...], face_right: bool, jitter_mm: float) -> dict[str, np.ndarray]:
    """Modelin noktalarının izdüşümü gibi: çizilen noktalar, jitter_mm kadar rastgele kayık."""
    rng = np.random.default_rng(1)
    out = {}
    for name in names:
        du, dv = rng.uniform(-jitter_mm, jitter_mm, 2)
        u, v = FRONT[name]
        out[name] = _to_px(u + du, v + dv, face_right)
    return out


def _moved(weights: dict[str, float], du_mm: float = 0.0, dv_mm: float = 0.0) -> dict[str, tuple[float, float]]:
    front = dict(FRONT)
    for name, w in weights.items():
        u, v = front[name]
        front[name] = (u + du_mm * w, v + dv_mm * w)
    return front


def _errors(
    model_front: dict[str, tuple[float, float]],
    face_right: bool = True,
    photo_front: dict[str, tuple[float, float]] = FRONT,
) -> dict[str, float]:
    priors = _points(profile.CHIN_PRIORS, face_right, jitter_mm=2.0)
    nose = _points(profile.NOSE_POINTS, face_right, jitter_mm=0.5)
    ahead = np.array([1.0 if face_right else -1.0, 0.0])
    return profile.shape_errors(
        _mask(photo_front, face_right), _mask(model_front, face_right), face_right, priors, nose, ahead, PX_PER_MM
    )


KEYS = {
    "profile_chin_signed_mm",
    "profile_chin_angle_signed_deg",
    *(f"profile_nose_{name}_signed_mm" for name in profile.NOSE_REGIONS),
}


def test_identical_silhouettes_give_zero() -> None:
    errors = _errors(FRONT)
    assert set(errors) == KEYS
    assert errors["profile_chin_signed_mm"] == 0.0
    for name in profile.NOSE_REGIONS:  # kontur, kendi silüetinin kenar alanında 0 okur (yarım piksel)
        assert abs(errors[f"profile_nose_{name}_signed_mm"]) < 0.05, name


def test_chin_forward_shows_only_in_chin() -> None:
    errors = _errors(_moved(CHIN_FORWARD, du_mm=2.0))
    assert errors["profile_chin_signed_mm"] == pytest.approx(2.0, abs=0.3)
    assert errors["profile_chin_angle_signed_deg"] > 1.0
    for name in profile.NOSE_REGIONS:
        assert abs(errors[f"profile_nose_{name}_signed_mm"]) < 0.05, name


def test_tip_forward_shows_in_tip_and_narrows_chin_angle() -> None:
    errors = _errors(_moved(TIP_FORWARD, du_mm=1.5))
    assert errors["profile_nose_tip_signed_mm"] > 0.6
    assert errors["profile_nose_tip_signed_mm"] > errors["profile_nose_dorsum_signed_mm"]
    assert abs(errors["profile_nose_root_signed_mm"]) < 0.05
    assert errors["profile_chin_signed_mm"] < -0.3  # çene burna göredir: uç öne çıkınca açı daralır


def test_deeper_root_shows_in_root() -> None:
    errors = _errors(_moved({"nasion": 1.0}, du_mm=-1.5))
    assert errors["profile_nose_root_signed_mm"] < -0.4
    assert errors["profile_nose_root_signed_mm"] < errors["profile_nose_dorsum_signed_mm"]
    assert abs(errors["profile_nose_tip_signed_mm"]) < 0.05


def test_hanging_columella_shows_in_columella() -> None:
    errors = _errors(_moved({"columella_point": 1.0, "infratip": 0.4}, dv_mm=1.5))
    assert errors["profile_nose_columella_signed_mm"] > 0.4  # model aşağıda: fotoğrafın dışında
    assert abs(errors["profile_nose_root_signed_mm"]) < 0.05


def test_mirrored_profile_gives_same_numbers() -> None:
    model = _moved({**CHIN_FORWARD, **TIP_FORWARD}, du_mm=2.0)
    right = _errors(model, face_right=True)
    left = _errors(model, face_right=False)
    assert set(right) == set(left) == KEYS
    for key, value in right.items():
        assert left[key] == pytest.approx(value, abs=0.05), key


def test_chin_without_peak_is_not_measured() -> None:
    # Çene ucundan sonra hat öne gidiyor (ör. silüete giren bir nesne): Pg' pencerenin ucuna düşer
    jutting = {**FRONT, "chin": (4.0, 106.0), "submental": (14.0, 112.0), "neck": (18.0, 118.0)}
    errors = _errors(FRONT, photo_front=jutting)
    assert "profile_chin_signed_mm" not in errors
    assert {f"profile_nose_{name}_signed_mm" for name in profile.NOSE_REGIONS} <= set(errors)


def test_thin_spur_is_cut_from_the_path() -> None:
    import cv2

    photo = _mask(FRONT).astype(np.uint8)
    start, end = _to_px(-1.0, 99.0, True), _to_px(40.0, 100.5, True)  # çeneden öne 1,5 mm kalın bir çubuk
    cv2.rectangle(photo, tuple(np.round(start).astype(int)), tuple(np.round(end).astype(int)), 1, -1)
    priors = _points(profile.CHIN_PRIORS, True, jitter_mm=0.0)
    path = profile.front_path(photo.astype(bool), True, priors["glabella"], priors["chin"], PX_PER_MM)
    assert path is not None
    assert (path[:, 0] - ORIGIN[0]).max() / PX_PER_MM < 18.0  # en öndeki nokta burun ucu, çubuk değil


def test_refine_never_returns_excluded_pixels() -> None:
    rgb = np.zeros((300, 300, 3), np.uint8)
    yy, xx = np.mgrid[:300, :300]
    disk = (yy - 150) ** 2 + (xx - 150) ** 2 < 80**2
    rgb[disk] = (200, 170, 150)
    coarse = (yy - 150) ** 2 + (xx - 150) ** 2 < 84**2  # kaba maske kenardan 4 px dışarıda
    exclude = (yy > 200) & disk
    out = profile.refine_silhouette(rgb, coarse, 4.0, exclude)
    assert not (out & exclude).any()
    kept = out & ~exclude
    assert np.mean(kept[disk & ~exclude]) > 0.97  # kişi kalır
    assert np.mean(out[~coarse]) == 0.0  # şeritten öteye taşmaz
    assert np.mean(out[coarse & ~disk]) < 0.5  # kenar görüntüye oturur


def test_missing_point_or_silhouette_gives_nothing() -> None:
    ahead = np.array([1.0, 0.0])
    priors = _points(profile.CHIN_PRIORS, True, 0.0)
    nose = _points(profile.NOSE_POINTS, True, 0.0)
    for drop_from in (priors, nose):
        partial = dict(drop_from)
        partial.pop(next(iter(partial)))
        args = (partial, nose) if drop_from is priors else (priors, partial)
        assert profile.shape_errors(_mask(FRONT), _mask(FRONT), True, *args, ahead, PX_PER_MM) == {}
    empty = np.zeros(SIZE, bool)
    assert profile.shape_errors(empty, _mask(FRONT), True, priors, nose, ahead, PX_PER_MM) == {}
