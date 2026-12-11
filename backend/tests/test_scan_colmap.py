"""COLMAP Docker çalıştırıcısı (pipeline/scan/colmap.py). Yüz verisi yok.

Docker ve imaj yoksa gerçek kapsayıcı testi atlanır; komutun kuruluşu sahte subprocess ile denetlenir.
"""

import os
import subprocess

import pytest

from app.pipeline.scan import colmap


def _proc(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def test_docker_yoksa_tarama_yok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(colmap.shutil, "which", lambda _name: None)
    status = colmap.colmap_status()
    assert not status.ok and "docker yok" in status.detail
    with pytest.raises(FileNotFoundError):
        colmap.run_colmap(["-h"], workdir=os.getcwd())


def test_imaj_yoksa_cekme_komutu_soylenir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(colmap.shutil, "which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(colmap.subprocess, "run", lambda *a, **k: _proc(1, stderr="No such image"))
    status = colmap.colmap_status()
    assert not status.ok and "docker pull" in status.detail


def test_gpu_satiri_baslik_atlanarak_okunur(monkeypatch: pytest.MonkeyPatch) -> None:
    outputs = iter([_proc(0, "sha256:abc"), _proc(0, "==========\n== CUDA ==\nGPU 0: Test GPU (UUID: x)\n")])
    monkeypatch.setattr(colmap.shutil, "which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(colmap.subprocess, "run", lambda *a, **k: next(outputs))
    status = colmap.colmap_status(gpu=True)
    assert status.ok and status.detail.endswith("kapsayıcıda GPU 0: Test GPU")


def test_komut_agsiz_kullanici_kimligiyle_yalniz_is_klasoru(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    seen: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        seen.append(cmd)
        return _proc(0)

    monkeypatch.setattr(colmap.shutil, "which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(colmap.subprocess, "run", fake_run)
    colmap.run_colmap(["feature_extractor", "--image_path", "images"], workdir=tmp_path)
    cmd = seen[0]
    assert cmd[cmd.index("--network") + 1] == "none"
    assert cmd[cmd.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    mounts = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-v"]
    assert mounts == [f"{tmp_path.resolve()}:{colmap.WORK_MOUNT}"]
    assert cmd[-4:] == ["colmap", "feature_extractor", "--image_path", "images"]
    assert "--gpus" in cmd


def test_hata_cikisi_istisna_olur(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(colmap.shutil, "which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(
        colmap.subprocess, "run", lambda *a, **k: _proc(2, stderr="satır 1\nhata: bozuk veritabanı")
    )
    with pytest.raises(subprocess.CalledProcessError) as err:
        colmap.run_colmap(["mapper"], workdir=tmp_path, gpu=False)
    assert "bozuk veritabanı" in err.value.stderr


@pytest.mark.skipif(not colmap.colmap_status().ok, reason="Docker ya da COLMAP imajı yok")
def test_gercek_kapsayicida_colmap_calisir(tmp_path) -> None:
    res = colmap.run_colmap(["help"], workdir=tmp_path, gpu=False, timeout_s=120)
    assert "COLMAP" in res.stdout
    assert list(tmp_path.iterdir()) == []  # iş klasörüne bir şey yazmadı
