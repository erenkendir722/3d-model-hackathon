"""Tek komutla tarama (pipeline/scan/run.py): sıra, kaldığı yerden sürme, uyarılar. Adımlar sahte; yüz verisi yok."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.pipeline.scan import colmap, dense, frames, masks, run, sfm


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    state = SimpleNamespace(calls=[], fail="", face=True, registered=95, gap=10.0, top=30.0)
    state.video, state.work = tmp_path / "video.mov", tmp_path / "is"
    state.video.write_bytes(b"x")

    def step(name: str, out: str, value: object):
        def call(*_a: object, **_k: object) -> object:
            state.calls.append(name)
            (state.work / out).mkdir()  # önceki çıktı silinmemişse patlar
            if state.fail == name:
                raise RuntimeError("bozuldu")
            return value() if callable(value) else value

        return call

    monkeypatch.setattr(colmap, "colmap_status", lambda gpu=False: colmap.ColmapStatus(True, "tamam"))
    monkeypatch.setattr(
        frames, "extract_scan_frames", step("frames", "images", lambda: [SimpleNamespace(face=state.face)])
    )
    monkeypatch.setattr(masks, "write_scan_masks", step("masks", "masks", {"masked": 1}))
    poses = lambda: sfm.SfmResult(state.work / "sparse" / "0", 100, state.registered, 9, 4.0, 1.0, 1)
    monkeypatch.setattr(sfm, "reconstruct_poses", step("poses", "sparse", poses))
    monkeypatch.setattr(dense, "surface_model", lambda work, _m: work / "sparse_surface")
    surface = dense.DenseResult(9, 8, 7, 6, state.work / "dense")
    monkeypatch.setattr(dense, "dense_surface", step("surface", "dense", surface))
    monkeypatch.setattr(
        run,
        "_check",
        lambda _w: {"view_gap_deg": state.gap, "view_gap_at": 175.0, "elevation_deg": [-9.0, state.top]},
    )
    state.stored, state.store_for_app = [], run._store_for_app
    monkeypatch.setattr(run, "_store_for_app", lambda work, video: state.stored.append((work, video)))
    return state


def test_butun_adimlar_sirayla_ve_ikinci_kez_kosmaz(fake: SimpleNamespace) -> None:
    out = run.run_scan(fake.video, fake.work)
    assert fake.calls == ["frames", "masks", "poses", "surface"] and out["warnings"] == []
    assert fake.stored == [(fake.work, fake.video)]  # uygulamanın ara sonuçları da taramayla birlikte hazır
    os.utime(fake.video, (0, 0))  # aynı video yeniden kopyalanmış
    run.run_scan(fake.video, fake.work)
    assert len(fake.calls) == 4
    run.run_scan(fake.video, fake.work, restart=True)
    assert len(fake.calls) == 8


@pytest.mark.parametrize("name", ["frames", "poses", "surface"])
def test_yarida_kalan_tarama_kaldigi_adimdan_surer(fake: SimpleNamespace, name: str) -> None:
    fake.fail = name
    with pytest.raises(RuntimeError, match="bozuldu"):
        run.run_scan(fake.video, fake.work)
    fake.fail, fake.calls = "", []
    run.run_scan(fake.video, fake.work)
    order = ["frames", "masks", "poses", "surface"]
    assert fake.calls == order[order.index(name) :]


def test_ara_sonuclar_saklanamazsa_tarama_yine_biter(
    fake: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(run, "_store_for_app", fake.store_for_app)  # gerçeği: sahte klasörde kamera dosyası yok
    run.run_scan(fake.video, fake.work)
    assert "ara sonuçlar saklanamadı" in caplog.text
    assert set(run.STEPS) == set(run.run_scan(fake.video, fake.work)["steps"])


def test_baska_videonun_ya_da_elle_yapilmis_taramanin_ustune_yazilmaz(fake: SimpleNamespace) -> None:
    run.run_scan(fake.video, fake.work)
    fake.video.write_bytes(b"baska")
    with pytest.raises(run.ScanError, match="başka bir video"):
        run.run_scan(fake.video, fake.work)
    (fake.work / run.STATE_FILE).unlink()
    for restart in (False, True):
        with pytest.raises(run.ScanError, match="üstüne yazılmadı"):
            run.run_scan(fake.video, fake.work, restart=restart)
    assert (fake.work / "dense").exists()


def test_uyarilar_ve_hatalar_turkce(fake: SimpleNamespace) -> None:
    fake.registered, fake.gap, fake.top = 40, 150.0, 8.0
    out = run.run_scan(fake.video, fake.work)
    assert (
        len(out["warnings"]) == 3
        and "tepesi" in out["warnings"][2]
        and "40/100" in out["warnings"][0]
        and "arkası" in out["warnings"][1]
    )
    fake.face = False
    with pytest.raises(run.ScanError, match="yüz bulunamadı"):
        run.run_scan(fake.video, fake.work, restart=True)
    with pytest.raises(run.ScanError, match="Video bulunamadı"):
        run.run_scan(fake.video.with_name("yok.mov"), fake.work)


def test_tarama_videodan_taninir(fake: SimpleNamespace, tmp_path: Path) -> None:
    assert run.find_scan(tmp_path / "yok.mov", tmp_path) is None  # tarama yoksa video okunmaz bile
    root = tmp_path / "eval"
    first, second = root / "a" / "_tarama" / "video", root / "b" / "_tarama" / "video"
    for fake.work, content in ((first, b"a"), (second, b"b")):
        fake.video.write_bytes(content)
        run.run_scan(fake.video, fake.work)
    upload = tmp_path / "yuklenen.mp4"  # uygulama videoyu başka adla saklar
    for content, scan in ((b"a", first), (b"b", second), (b"a, yeniden kodlanmis", None)):
        upload.write_bytes(content)
        assert run.find_scan(upload, root) == scan


def test_bitmemis_ya_da_bozuk_tarama_kullanilmaz(fake: SimpleNamespace, tmp_path: Path) -> None:
    root = tmp_path / "eval"
    old, new = root / "a" / "_tarama" / "video", root / "a" / "_tarama" / "ikinci"
    for age, fake.work in ((2, old), (1, new)):
        run.run_scan(fake.video, fake.work)
        os.utime(fake.work / run.STATE_FILE, (1e9 - age, 1e9 - age))
    assert run.find_scan(fake.video, root) == new  # aynı videonun iki taraması: son biten
    fake.fail = "surface"
    with pytest.raises(RuntimeError, match="bozuldu"):
        run.run_scan(fake.video, new, restart=True)
    assert run.find_scan(fake.video, root) == old
    (old / run.STATE_FILE).write_text("{yarım", encoding="utf-8")
    assert run.find_scan(fake.video, root) is None


def test_kamerasiz_kalan_en_buyuk_aci() -> None:
    assert run.view_gap([-90.0, -45.0, 0.0, 45.0, 90.0]) == (180.0, -180.0)
    gap, _ = run.view_gap([170.0, -170.0, 0.0, 60.0, 120.0, -60.0, -120.0])
    assert gap == pytest.approx(60.0)
    assert run.view_gap([])[0] == 360.0
