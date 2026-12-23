"""Tarama karesi seçimi ve maskeleri (pipeline/scan/frames.py, masks.py). Sentetik video ve sayılar; yüz verisi yok."""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.pipeline.scan import frames, masks
from app.pipeline.scan.frames import Candidate, select_frames


def _sweep(n: int = 300, blur_at: int | None = None) -> list[Candidate]:
    """Baş −80° → +80° döner; ortada hızlı, uçlarda yavaş (açı = 80·sin(...))."""
    t = np.linspace(0.0, 10.0, n)
    yaw = 80.0 * np.sin(np.pi * (t / 10.0 - 0.5))
    sharp = np.full(n, 100.0)
    if blur_at is not None:
        sharp[blur_at] = 1.0
    return [Candidate(i, float(t[i]), float(yaw[i]), 0.0, float(sharp[i])) for i in range(n)]


def test_aci_boyunca_esit_dagilir_ve_sira_korunur() -> None:
    cands = _sweep()
    picked = select_frames(cands, target=20)
    assert picked == sorted(picked) and 18 <= len(picked) <= 20
    yaw = np.array([cands[i].yaw for i in picked])
    step = np.diff(yaw)
    assert (step > 0).all()
    assert step.max() < 2.0 * np.median(step)  # açı adımları eşit (zamana göre seçimde ortada ~3 kat seyrek)
    t = np.array([cands[i].t for i in picked])
    assert np.diff(t).max() > 2.5 * np.diff(t).min()  # zaman adımları değil


def test_bulanik_kare_secilmez() -> None:
    plain = select_frames(_sweep(), target=20)
    blur = plain[len(plain) // 2]
    again = select_frames(_sweep(blur_at=blur), target=20)
    assert blur not in again and len(again) == len(plain)


def test_yuz_yoksa_zamana_gore() -> None:
    cands = [Candidate(i, i * 0.1, None, None, 50.0 + (i % 3)) for i in range(90)]
    picked = select_frames(cands, target=10)
    assert len(picked) == 10
    gaps = np.diff([cands[i].t for i in picked])
    assert gaps.max() - gaps.min() <= 0.31


def test_sentetik_videodan_tam_cozunurlukte_kare(tmp_path) -> None:
    video = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    if not writer.isOpened():
        pytest.skip("mp4v yazıcısı yok")
    rng = np.random.default_rng(0)
    for i in range(90):
        frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        cv2.putText(frame, str(i), (100, 130), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        writer.write(frame)
    writer.release()
    out = tmp_path / "tarama"
    got = frames.extract_scan_frames(video, out, target=12)
    assert 8 <= len(got) <= 12
    assert [f.index for f in got] == sorted(f.index for f in got)
    img = cv2.imread(str(out / "images" / got[0].file))
    assert img.shape == (240, 320, 3)  # küçültülmeden
    summary = json.loads((out / "frames.json").read_text(encoding="utf-8"))
    assert summary["selected"] == len(got) and summary["video_frames"] == 90


def test_maskeler_colmap_adiyla_kafa_yoksa_yazilmaz(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = tmp_path / "images"
    images.mkdir()
    for name in ("frame_00001.jpg", "frame_00002.jpg"):
        cv2.imwrite(str(images / name), np.full((40, 30, 3), 128, np.uint8))

    def fake_masks(rgb: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        if rgb.shape != (40, 30, 3):
            return None, None
        fake_masks.calls += 1
        if fake_masks.calls == 2:
            return None, None  # ikinci karede kafa yok
        m = np.zeros(rgb.shape[:2], bool)
        m[10:30, 5:25] = True
        hair = np.zeros_like(m)
        hair[10:14, 5:25] = True
        return m, hair

    fake_masks.calls = 0
    monkeypatch.setattr(masks, "frame_masks", fake_masks)
    summary = masks.write_scan_masks(tmp_path)
    assert summary["masked"] == 1 and summary["missing"] == 1
    for folder, rows in (("masks", 20), (masks.HAIR_MASK_DIR, 4)):  # kafa ve saç maskesi aynı adla
        written = sorted(p.name for p in (tmp_path / folder).iterdir())
        assert written == ["frame_00001.jpg.png"]
        m = cv2.imread(str(tmp_path / folder / written[0]), cv2.IMREAD_GRAYSCALE)
        assert m.shape == (40, 30) and set(np.unique(m)) == {0, 255} and (m > 0).sum() == rows * 20

    fake_masks.calls = 0  # yalnız saç: var olan kafa maskesine dokunulmaz
    (tmp_path / "masks" / "frame_00001.jpg.png").unlink()
    masks.write_scan_masks(tmp_path, names=["frame_00001.jpg"], hair_only=True)
    assert not (tmp_path / "masks" / "frame_00001.jpg.png").exists()
    assert (tmp_path / masks.HAIR_MASK_DIR / "frame_00001.jpg.png").exists()


def test_bas_kadraji_doldurunca_maske_dolgulu_kareden_gelir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Olduğu gibi bölütlenen karede kişi bulunamıyor (başın arkası), çevresine pay eklenmişinde bulunuyor."""
    from app.pipeline import segmentation
    from app.pipeline.texture import projection

    head = (slice(30, 90), slice(15, 65))  # karedeki yeri
    sizes: list[tuple[int, int]] = []

    def fake_segment(rgb: np.ndarray) -> segmentation.Masks:
        h, w = rgb.shape[:2]
        sizes.append((h, w))
        person, hair = np.zeros((h, w), bool), np.zeros((h, w), bool)
        if fake_segment.finds(h):
            pad = (h - 120) // 2
            person[head[0].start + pad : head[0].stop + pad, head[1].start + pad : head[1].stop + pad] = True
            hair[: 40 + pad] = True  # saç maskesi başın dışına da taşıyor: kafa maskesiyle kesilir
        return segmentation.Masks(person=person, hair=hair, face_skin=person)

    monkeypatch.setattr(segmentation, "segment", fake_segment)
    monkeypatch.setattr(projection, "texture_foreground", lambda seg: seg.person)
    rgb = np.full((120, 80, 3), 90, np.uint8)

    fake_segment.finds = lambda h: h > 120
    mask, hair = masks.frame_masks(rgb)
    assert sizes == [(120, 80), (240, 200)]
    want = np.zeros((120, 80), bool)
    want[head] = True
    np.testing.assert_array_equal(mask, want)
    want[40:] = False
    np.testing.assert_array_equal(hair, want)

    fake_segment.finds = lambda h: False
    assert masks.frame_masks(rgb) == (None, None)
