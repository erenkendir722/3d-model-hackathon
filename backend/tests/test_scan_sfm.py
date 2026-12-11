"""Tarama SfM adımı (pipeline/scan/sfm.py), sahte COLMAP ile: komut sırası, rapor okuma, parça seçimi."""

import subprocess
from pathlib import Path

import pytest

from app.pipeline.scan import sfm

ANALYZER = {
    "sparse/0": "Cameras: 1\nRegistered frames: 40\nPoints: 9000\nMean track length: 4.1\nMean reprojection error: 0.71px",
    "sparse/1": "Cameras: 1\nRegistered frames: 95\nPoints: 21000\nMean track length: 5.3\nMean reprojection error: 0.64px",
}


def _fake(calls: list[list[str]], models: tuple[str, ...]):
    def run(
        args: list[str], work: Path, gpu: bool = True, timeout_s: float = 0
    ) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[0] == "mapper":
            for m in models:
                (work / m).mkdir(parents=True)
                (work / m / "images.bin").write_bytes(b"")
        if args[0] == "model_analyzer":
            return subprocess.CompletedProcess(args, 0, "", ANALYZER[args[2]])  # COLMAP günlüğü stderr'de
        return subprocess.CompletedProcess(args, 0, "", "")

    return run


def _work(tmp_path: Path, n: int = 5) -> Path:
    (tmp_path / "images").mkdir()
    for i in range(n):
        (tmp_path / "images" / f"frame_{i:05d}.jpg").write_bytes(b"x")
    return tmp_path


def test_en_cok_kareli_parca_secilir_ve_rapor_okunur(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(sfm, "run_colmap", _fake(calls, ("sparse/0", "sparse/1")))
    res = sfm.reconstruct_poses(_work(tmp_path, 120))
    assert [c[0] for c in calls[:3]] == ["feature_extractor", "sequential_matcher", "mapper"]
    extract = calls[0]
    assert extract[extract.index("--ImageReader.single_camera") + 1] == "1"
    assert extract[extract.index("--FeatureExtraction.use_gpu") + 1] == "0"  # varsayılan: CPU SIFT (BSD)
    assert "--ImageReader.mask_path" not in extract  # maske klasörü yoksa maskesiz
    assert res.model_dir.name == "1" and res.models == 2
    assert (res.registered, res.points, res.images) == (95, 21000, 120)
    assert res.reproj_px == pytest.approx(0.64) and res.track_length == pytest.approx(5.3)


def test_parca_yoksa_hata(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sfm, "run_colmap", _fake([], ()))
    with pytest.raises(RuntimeError, match="kaydedemedi"):
        sfm.reconstruct_poses(_work(tmp_path))


def test_az_kareyle_baslamaz(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="az"):
        sfm.reconstruct_poses(_work(tmp_path, 2))


def test_varsayilan_yalniz_bas_ozellikleri(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(sfm, "run_colmap", _fake(calls, ("sparse/0",)))
    work = _work(tmp_path)
    (work / "masks").mkdir()
    sfm.reconstruct_poses(work)
    extract = calls[0]
    assert extract[extract.index("--ImageReader.mask_path") + 1] == "masks"  # pozlar başa göre
