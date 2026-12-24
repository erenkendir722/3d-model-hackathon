"""Taramanın yanında saklanan ara sonuçlar (scan/cache.py): aynı kaynakta okunur, değişende yeniden hesaplanır."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from app.pipeline import io as video_io
from app.pipeline.scan import cache, points


def test_dosya_yalniz_kendi_damgasiyla_okunur(tmp_path: Path) -> None:
    path = tmp_path / "ara.npz"
    assert cache.read(path, "a") is None  # yok
    cache.write(path, "a", {"x": np.arange(3), "y": np.zeros((2, 2), np.uint8)})
    kept = cache.read(path, "a")
    assert kept is not None and kept["x"].tolist() == [0, 1, 2] and kept["y"].shape == (2, 2)
    assert cache.read(path, "b") is None  # kaynak değişmiş
    whole = path.read_bytes()
    for broken in (b"", b"npz degil", whole[: len(whole) // 2]):
        path.write_bytes(broken)
        assert cache.read(path, "a") is None
    cache.write(path, "b", {"x": np.arange(2)})  # bozuğun yerine yenisi
    assert cache.read(path, "b")["x"].tolist() == [0, 1]
    assert [p.name for p in tmp_path.iterdir()] == ["ara.npz"]  # geçici dosya kalmaz
    cache.write(tmp_path / "yok" / "ara.npz", "a", {"x": np.arange(3)})  # yazılamazsa akış sürer


def _frames(n: int) -> list[video_io.VideoFrame]:
    rng = np.random.default_rng(0)
    return [
        video_io.VideoFrame(rng.integers(0, 255, (6, 4, 3), np.uint8), 10 * i, 0.31 * i, 1.5 * i)
        for i in range(n)
    ]


def test_videonun_kareleri_bir_kez_cozulur(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    decoded: list[int] = []

    def extract(_video: Path, max_frames: int, deadline_s: float) -> list[video_io.VideoFrame]:
        decoded.append(max_frames)
        return _frames(max_frames)

    monkeypatch.setattr(video_io, "extract_video_frames", extract)
    state = tmp_path / "scan.json"
    state.write_text(json.dumps({"video": "ozet-a"}), encoding="utf-8")
    first = cache.video_frames(tmp_path, tmp_path / "v.mov", 3)
    again = cache.video_frames(tmp_path, tmp_path / "v.mov", 3)
    assert decoded == [3]
    for a, b in zip(first, again, strict=True):
        assert np.array_equal(a.rgb, b.rgb) and b.rgb.dtype == np.uint8
        assert (a.index, a.t, a.sharpness) == (b.index, b.t, b.sharpness)
    cache.video_frames(tmp_path, tmp_path / "v.mov", 2)  # başka ayar
    state.write_text(json.dumps({"video": "ozet-b"}), encoding="utf-8")  # klasör başka videoya geçmiş
    cache.video_frames(tmp_path, tmp_path / "v.mov", 2)
    assert decoded == [3, 2, 2]


def test_suresi_dolan_ya_da_bos_video_saklanmaz(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "scan.json").write_text(json.dumps({"video": "a"}), encoding="utf-8")
    monkeypatch.setattr(video_io, "extract_video_frames", lambda *_a, **_k: _frames(2))
    assert len(cache.video_frames(tmp_path, tmp_path / "v.mov", 2, deadline_s=0.0)) == 2
    assert not (tmp_path / cache.FRAMES_CACHE).exists()  # videonun sonu eksik kalmış olabilir
    monkeypatch.setattr(video_io, "extract_video_frames", lambda *_a, **_k: [])
    assert cache.video_frames(tmp_path, tmp_path / "v.mov", 2) == []
    assert not (tmp_path / cache.FRAMES_CACHE).exists()


@pytest.mark.parametrize("colored", [True, False])
def test_tarama_noktalari_bir_kez_hesaplanir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, colored: bool
) -> None:
    dense, model, masks = tmp_path / "dense", tmp_path / "sparse_txt", tmp_path / "masks_hair"
    for folder in (dense, model):
        folder.mkdir()
    for path in (dense / "head.ply", dense / "fused.ply.vis", model / "images.txt", model / "cameras.txt"):
        path.write_bytes(b"x")
    calls: list[Path] = []
    extra = np.full((5, 3), 7, np.uint8) if colored else None
    scan = points.ScanPoints(np.random.default_rng(0).normal(size=(5, 3)), np.array([0, 1, np.nan, 0.5, 1]), extra)

    def compute(work: Path, _cams: object) -> points.ScanPoints:
        calls.append(work)
        masks.mkdir(exist_ok=True)
        (masks / "a.png").write_bytes(b"maske")  # eksik saç maskeleri hesap sırasında yazılır
        return scan

    monkeypatch.setattr(points, "_read_scan_points", compute)
    first, again = points.load_scan_points(tmp_path, []), points.load_scan_points(tmp_path, [])
    assert first is scan and len(calls) == 1
    assert np.array_equal(again.points, scan.points) and np.array_equal(again.hair, scan.hair, equal_nan=True)
    assert again.normals is None and (again.colors is None) == (extra is None)
    os.utime(masks / "a.png", ns=(1, 1))  # maske yeniden çıkarılmış
    points.load_scan_points(tmp_path, [])
    (dense / "head.ply").write_bytes(b"baska yuzey")
    points.load_scan_points(tmp_path, [])
    assert len(calls) == 3
