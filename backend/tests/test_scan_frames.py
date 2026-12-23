"""Tarama karesi seçimi ve maskeleri (pipeline/scan/frames.py, masks.py). Sentetik video ve sayılar; yüz verisi yok."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.pipeline.scan import frames, masks


def test_kisa_sahte_yuz_atilir() -> None:
    t = np.concatenate([np.arange(0, 5, 0.2), [8.0, 8.2], np.arange(11, 16, 0.2)])
    yaw = np.concatenate([np.linspace(0, 70, 25), [5.0, 8.0], np.linspace(-70, 0, 25)])
    good = frames.reliable_faces(t, yaw)
    assert not good[25:27].any() and good[:25].all() and good[27:].all()
    # aralık kısa olsa da açının sıçraması diziyi böler
    good = frames.reliable_faces(np.arange(20) * 0.2, np.r_[np.full(9, 60.0), 0.0, np.full(10, 65.0)])
    assert good.sum() == 19 and not good[9]
    assert frames.reliable_faces(np.zeros(0), np.zeros(0)).shape == (0,)


def test_kaba_yon_basin_arkasindan_gecer() -> None:
    t = np.arange(0, 20, 0.1)
    face_t = np.concatenate([np.arange(0, 5.01, 0.2), np.arange(15, 20, 0.2)])
    out_side = np.linspace(0, 70, 26)
    turn = frames.rough_yaw(t, face_t, np.concatenate([out_side, np.linspace(-70, 0, 25)]))
    assert frames.yaw_gap(turn[t.searchsorted(10.0)], 180.0) < 5.0
    back = frames.rough_yaw(t, face_t, np.concatenate([out_side, np.linspace(70, 0, 25)]))
    middle = back[(t > 5) & (t < 15)]
    assert middle.max() > 120.0 and middle.max() <= 180.0 and middle.min() >= 69.0
    front = frames.rough_yaw(t, face_t, np.concatenate([np.zeros(26), np.zeros(25)]))
    assert (front == 0).all()  # önden bakarken yüz kaybolursa arkaya geçilmiş sayılmaz


def test_kameranin_hizi_videodan_olculur() -> None:
    t = np.arange(0, 20, 0.2)
    assert frames.camera_speed(t, np.where(t < 10, 0.0, (t - 10) * 7.0)) == pytest.approx(7.0, abs=0.5)
    assert frames.camera_speed(t, np.zeros(100)) == frames.CAMERA_DEG_PER_S  # kamera duruyor: ölçülemez
    assert frames.camera_speed(t[:1], np.zeros(1)) == frames.CAMERA_DEG_PER_S


def test_video_basin_arkasindan_baslayip_orada_bitebilir() -> None:
    t = np.arange(0, 30, 0.1)
    face_t = np.arange(10, 20, 0.2)
    yaw = frames.rough_yaw(t, face_t, np.linspace(-70, 60, 50))  # ~13°/sn
    assert frames.yaw_gap(yaw[0], 180.0) < 1.0 and frames.yaw_gap(yaw[-1], 180.0) < 5.0
    assert (np.abs(yaw) <= 180.0).all()
    assert abs(yaw[t.searchsorted(9.0)] + 83.3) < 2.0  # yandan arkaya doğru, videonun kendi hızıyla
    still = frames.rough_yaw(t, face_t, np.zeros(50))
    assert (still == 0).all()


def test_arkada_sik_onde_seyrek_en_net_kare() -> None:
    t = np.arange(0, 20, 1 / 30)
    yaw = np.where(t < 10, 0.0, 180.0)
    sharp = np.full(len(t), 100.0)
    sharp[[3, 7]] = [500.0, 1.0]
    picked = frames.select_frames(t, yaw, sharp)
    assert picked == sorted(set(picked)) and 3 in picked
    front, back = [i for i in picked if t[i] < 10], [i for i in picked if t[i] >= 10]
    assert 38 <= len(front) <= 42 and 97 <= len(back) <= 103


def test_uzun_videoda_kare_sayisi_sinirli() -> None:
    t = np.arange(0, 600, 1 / 30)
    picked = frames.select_frames(t, np.zeros(len(t)), np.ones(len(t)))
    assert 0.95 * frames.SCAN_MAX_FRAMES <= len(picked) <= frames.SCAN_MAX_FRAMES


def test_sentetik_videodan_tam_cozunurlukte_kare(tmp_path) -> None:
    video = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    if not writer.isOpened():
        pytest.skip("mp4v yazıcısı yok")
    rng = np.random.default_rng(0)
    for _ in range(90):
        writer.write(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))
    writer.release()
    out = tmp_path / "tarama"
    got = frames.extract_scan_frames(video, out)
    assert 11 <= len(got) <= 13 and not any(f.face for f in got)
    assert [f.index for f in got] == sorted(f.index for f in got)
    assert cv2.imread(str(out / "images" / got[0].file)).shape == (240, 320, 3)  # küçültülmeden
    assert cv2.imread(str(out / frames.GRAY_DIR / got[0].file), cv2.IMREAD_UNCHANGED).shape == (240, 320)
    assert frames.read_frames(out) == got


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
