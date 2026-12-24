"""Profil silüeti (segmentation.person_silhouette): kırpma geometrisi ve yedek yol. Ağ sahtedir, görüntü sentetik."""

import numpy as np
import pytest

from app.pipeline import orchestrator, segmentation


def _person(h: int = 240, w: int = 135) -> np.ndarray:
    """Alt kenara dayanan gövde ve üstünde baş: kişi maskesine benzer bir biçim."""
    yy, xx = np.mgrid[0:h, 0:w]
    head = ((yy - 90) / 50) ** 2 + ((xx - 60) / 34) ** 2 <= 1
    return head | ((yy > 130) & (np.abs(xx - 60) < 45))


def test_profil_silueti_kirpmalari_yerine_koyar(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("cv2")
    person = _person()
    rgb = np.where(person[..., None], 200, 20).astype(np.uint8).repeat(3, axis=2)
    shapes: list[tuple[int, int]] = []

    def fake(image: np.ndarray) -> np.ndarray:
        shapes.append(image.shape[:2])
        return image[..., 0].astype(np.float32) / 255.0

    monkeypatch.setattr(segmentation, "_person_probability", fake)
    out = segmentation.person_silhouette(rgb)
    assert out is not None and out.shape == person.shape and out.dtype == bool
    assert (out == person).all()  # kırpma, dolgu ve ayna geri alınınca maske aynı yerde
    assert shapes[0] == person.shape
    crops = shapes[1:]
    assert len(crops) == 2 * len(segmentation.SILHOUETTE_CROP_PADS)
    assert all(h == w for h, w in crops)  # ağın girdisi karedir: başın oranı bozulmaz


def test_profil_silueti_tek_karedeki_kopmayi_oylar(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bütün karede (ve kırpmaların azınlığında) burnu kesilen kişi, çoğunluğun gördüğü biçimde döner."""
    pytest.importorskip("cv2")
    person = _person()
    rgb = np.where(person[..., None], 200, 20).astype(np.uint8).repeat(3, axis=2)
    calls = {"n": 0}

    def fake(image: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        prob = image[..., 0].astype(np.float32) / 255.0
        if calls["n"] in (1, 2, 3, 4):  # bütün kare ve iki kırpma: kişinin yarısı yok
            prob[:, prob.shape[1] // 2 :] = 0.0
        return prob

    monkeypatch.setattr(segmentation, "_person_probability", fake)
    out = segmentation.person_silhouette(rgb)
    assert out is not None and (out == person).mean() > 0.99


def test_profil_silueti_kisi_yoksa_none(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("cv2")
    monkeypatch.setattr(segmentation, "_person_probability", lambda im: np.zeros(im.shape[:2], np.float32))
    assert segmentation.person_silhouette(np.zeros((60, 40, 3), np.uint8)) is None


def test_orkestrator_silueti_cikaramazsa_kaba_maskeyi_kullanir(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = orchestrator.Context(inputs=orchestrator.JobInputs(photos={}))
    coarse, fine = np.zeros((8, 8), bool), np.ones((8, 8), bool)
    img = np.zeros((8, 8, 3), np.uint8)
    monkeypatch.setattr(segmentation, "person_silhouette", lambda im: fine)
    assert orchestrator._profile_silhouette(ctx, "right90", img, coarse) is fine
    monkeypatch.setattr(segmentation, "person_silhouette", lambda im: None)
    assert orchestrator._profile_silhouette(ctx, "right90", img, coarse) is coarse

    def boom(im: np.ndarray) -> np.ndarray:
        raise FileNotFoundError("model yok")

    monkeypatch.setattr(segmentation, "person_silhouette", boom)
    assert orchestrator._profile_silhouette(ctx, "right90", img, coarse) is coarse
    assert orchestrator._profile_silhouette(ctx, "right90", img, None) is None
