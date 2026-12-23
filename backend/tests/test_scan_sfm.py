"""Tarama SfM adımı (pipeline/scan/sfm.py), sahte COLMAP ile: komut sırası, rapor okuma, parça seçimi."""

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from app.pipeline.scan import sfm
from app.pipeline.scan.frames import ScanFrame

ANALYZER = {
    "sparse/0": "Cameras: 1\nRegistered frames: 40\nPoints: 9000\nMean track length: 4.1\nMean reprojection error: 0.71px",
    "sparse/1": "Cameras: 1\nRegistered frames: 95\nPoints: 21000\nMean track length: 5.3\nMean reprojection error: 0.64px",
}


def _fake(calls: list[list[str]], models: tuple[str, ...], more: str = ""):
    def run(
        args: list[str], work: Path, gpu: bool = True, timeout_s: float = 0
    ) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[0] == "mapper" and "--input_path" in args:
            if not more:
                raise subprocess.CalledProcessError(1, args)
        elif args[0] == "mapper":
            for m in models:
                (work / m).mkdir(parents=True)
                (work / m / "images.bin").write_bytes(b"")
        if args[0] == "model_analyzer":
            report = more if args[2] == sfm.EXTEND_DIR else ANALYZER[args[2]]
            return subprocess.CompletedProcess(args, 0, "", report)  # COLMAP günlüğü stderr'de
        return subprocess.CompletedProcess(args, 0, "", "")

    return run


def _work(tmp_path: Path, n: int = 5) -> Path:
    rows = [asdict(ScanFrame(i, i * 0.25, 0.0, True, 1.0, f"frame_{i:05d}.jpg")) for i in range(n)]
    (tmp_path / "frames.json").write_text(json.dumps({"frames": rows}), encoding="utf-8")
    return tmp_path


def test_en_cok_kareli_parca_secilir_ve_rapor_okunur(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(sfm, "run_colmap", _fake(calls, ("sparse/0", "sparse/1")))
    res = sfm.reconstruct_poses(_work(tmp_path, 120))
    assert [c[0] for c in calls[:3]] == ["feature_extractor", "matches_importer", "mapper"]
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


def test_ciftler_komsu_ve_ayni_yone_donen_turlar() -> None:
    def frame(i: int, t: float, yaw: float) -> ScanFrame:
        return ScanFrame(i, t, yaw, True, 1.0, str(i))

    got = sfm.match_pairs(
        [frame(0, 0.0, 0.0), frame(1, 1.0, 90.0), frame(2, 10.0, 355.0), frame(3, 11.0, 180.0)]
    )
    assert got == [("0", "1"), ("0", "2"), ("2", "3")]  # 355° ile 0° komşu; 90° ile 180° değil


@pytest.mark.parametrize(
    ("frames", "error", "taken"),
    [(118, 0.70, True), (95, 0.64, False), (118, 0.95, False)],  # büyüdü; büyümedi; büyüdü ama bozuldu
)
def test_yerlesmeyen_kareler_ikinci_geciste_eklenir(
    tmp_path, monkeypatch: pytest.MonkeyPatch, frames: int, error: float, taken: bool
) -> None:
    calls: list[list[str]] = []
    more = f"Registered frames: {frames}\nPoints: 25000\nMean track length: 5.4\nMean reprojection error: {error}px"
    monkeypatch.setattr(sfm, "run_colmap", _fake(calls, ("sparse/0", "sparse/1"), more))
    res = sfm.reconstruct_poses(_work(tmp_path, 120))
    second = [c for c in calls if c[0] == "mapper"][1]
    assert second[second.index("--input_path") + 1] == "sparse/1"
    assert (res.model_dir.name, res.registered) == ((sfm.EXTEND_DIR, frames) if taken else ("1", 95))


def test_ikinci_gecis_bozulursa_ilk_model_kalir_hepsi_yerlestiyse_kosmaz(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(sfm, "run_colmap", _fake(calls, ("sparse/1",)))
    assert sfm.reconstruct_poses(_work(tmp_path, 120)).registered == 95  # ikinci geçiş hata verdi
    calls.clear()
    assert sfm.reconstruct_poses(_work(tmp_path, 95)).registered == 95  # önceki koşunun klasörleri silinir
    assert sum(c[0] == "mapper" for c in calls) == 1
