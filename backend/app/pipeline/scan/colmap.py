"""COLMAP'i sabit sürümlü Docker imajında çalıştırır (Faz 2.1). Sahip: Eren.

Neden Docker (Eren'in kararı, 10 Aralık): laboratuvar makinesi paylaşımlı ve sudo yok. İmaj makineye hiçbir şey
kurmaz, tek komutla silinir. COLMAP'in yoğun yüzeyi (PatchMatch) yalnız CUDA ile çalışır; resmi imaj CUDA'lıdır.
Sürüm `scan_colmap_image` ile sabittir (`latest` değil): aynı kareler aynı sonucu verir.

Kişisel veri: kapsayıcı ağsızdır (`--network none`), yalnız iş klasörü bağlanır ve kullanıcının kimliğiyle
çalışır (çıktı dosyaları root'a ait kalmaz). Kapsayıcı `--rm` ile biter; geride kopya kalmaz.

Lisans: COLMAP BSD. GPU'daki SIFT (SiftGPU) yalnız eğitim/araştırma/kâr amacı gütmeyen kullanıma açık (✖);
CPU'daki SIFT (VLFeat) BSD (THIRD_PARTY_LICENSES.md).
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

WORK_MOUNT = "/work"  # iş klasörünün kapsayıcıdaki yolu


@dataclass(frozen=True)
class ColmapStatus:
    ok: bool
    detail: str  # Türkçe: sürüm ya da eksik olan ve çözümü


def _docker() -> str | None:
    return shutil.which("docker")


def _image() -> str:
    from app.config import get_settings

    return get_settings().scan_colmap_image


def colmap_status(gpu: bool = False, timeout_s: float = 60.0) -> ColmapStatus:
    """Docker, imaj ve (gpu=True ise) kapsayıcıda GPU var mı. gpu=True kapsayıcı başlatır (~2 sn)."""
    docker = _docker()
    if docker is None:
        return ColmapStatus(False, "docker yok")
    image = _image()
    try:
        found = subprocess.run(
            [docker, "image", "inspect", "--format", "{{.Id}}", image],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return ColmapStatus(False, f"docker çalıştırılamadı: {exc}")
    if found.returncode != 0:
        return ColmapStatus(False, f"imaj yok: docker pull {image}")
    short = image.split("@")[0]
    if not gpu:
        return ColmapStatus(True, short)
    try:
        res = subprocess.run(
            [docker, "run", "--rm", "--network", "none", "--gpus", "all", image, "nvidia-smi", "-L"],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return ColmapStatus(False, f"kapsayıcı başlatılamadı: {exc}")
    gpus = [line.split(" (UUID")[0] for line in res.stdout.splitlines() if line.startswith("GPU ")]
    if res.returncode != 0 or not gpus:
        tail = (res.stderr or res.stdout).strip().splitlines()[-1:] or ["?"]
        return ColmapStatus(False, f"kapsayıcıda GPU yok ({tail[0]}); NVIDIA container toolkit gerekir")
    return ColmapStatus(True, f"{short}, kapsayıcıda {gpus[0]}")


def run_colmap(
    args: list[str], workdir: Path, gpu: bool = True, timeout_s: float = 3600.0
) -> subprocess.CompletedProcess[str]:
    """`colmap <args>` komutunu iş klasörü /work'e bağlı kapsayıcıda çalıştırır. Yollar /work'e göredir.

    Başarısızsa subprocess.CalledProcessError fırlatır (çıktının sonu mesajda); çağıran Yol 1'e düşer."""
    docker = _docker()
    if docker is None:
        raise FileNotFoundError("docker yok")
    workdir = Path(workdir).resolve()
    cmd = [
        docker,
        "run",
        "--rm",
        "--network",
        "none",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
        "-v",
        f"{workdir}:{WORK_MOUNT}",
        "-w",
        WORK_MOUNT,
    ]
    if gpu:
        cmd += ["--gpus", "all"]
    cmd += [_image(), "colmap", *args]
    log.info("colmap %s", " ".join(args[:1]))
    res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout_s)
    if res.returncode != 0:
        tail = "\n".join((res.stderr or res.stdout).strip().splitlines()[-15:])
        raise subprocess.CalledProcessError(res.returncode, cmd, output=res.stdout, stderr=tail)
    return res
