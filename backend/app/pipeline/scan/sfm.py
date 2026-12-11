"""Tarama karelerinden kamera pozları: COLMAP SfM (Faz 2.4). Sahip: Eren.

Akış (iş klasöründe, colmap.run_colmap ile):
1. feature_extractor: SIFT. Kareler aynı videodan: tek kamera, OPENCV modeli (odak, merkez, 2 radyal + 2 teğet).
   Varsayılan olarak yalnız baş ve boyun maskesindeki özellikler kullanılır (`mask_background=True`): pozlar başa
   göre bulunur. Plan arka planın poza yardım edeceğini varsayıyordu (kişi sabitse). Set A'da (10 Aralık) kamera
   başın çevresinde dolaştı ama kişi arka plana göre kımıldadı: arka planla bulunan pozlarda (134/134 kare) yüz
   noktalarının üçgenleme hatası medyanı 19,3 px (burun 25), yalnız başla (93/134 kare, yaw yine −74…+79°)
   4,6 px (burun 5). Yoğun yüzey başa göre tutarlı pozlar ister.
2. sequential_matcher: kareler zaman sırasında; her kare sonraki SCAN_MATCH_OVERLAP kareyle (ve karesel
   atlamalarla) eşlenir.
3. mapper: artımlı SfM. Birden çok parça çıkarsa en çok kare kaydedilen alınır.
4. model_analyzer: kayıtlı kare oranı, nokta sayısı, iz uzunluğu ve yeniden izdüşüm hatası raporlanır.

SIFT CPU'da (VLFeat, BSD) ya da GPU'da (SiftGPU, yalnız ticari olmayan kullanım; THIRD_PARTY_LICENSES.md).
"""

from __future__ import annotations

import logging
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.pipeline.scan.colmap import run_colmap

log = logging.getLogger(__name__)

SCAN_MATCH_OVERLAP = 15
SCAN_SIFT_MAX_IMAGE = 3200  # SIFT bu uzun kenarda (4K kare küçültülür)
# CPU SIFT iş parçacığı başına bellek (GB): 3200 px'lik karede ~2 GB. Varsayılan (bütün çekirdekler) 24 çekirdek ve
# 30 GB'lık laboratuvar makinesinde belleği bitirip kapsayıcıyı öldürüyordu (çıkış 137).
SCAN_SIFT_CPU_GB_PER_THREAD = 2.5


@dataclass
class SfmResult:
    model_dir: Path  # en büyük parça (cameras, images, points3D)
    images: int  # toplam kare
    registered: int
    points: int
    track_length: float
    reproj_px: float
    models: int  # mapper'ın bulduğu parça sayısı
    seconds: dict[str, float] = field(default_factory=dict)

    @property
    def registered_frac(self) -> float:
        return self.registered / max(self.images, 1)


def _cpu_sift_threads() -> int:
    """Boş belleğe sığan CPU SIFT iş parçacığı sayısı (en az 1, en çok çekirdek sayısı)."""
    import os

    available_gb = 8.0
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    available_gb = int(line.split()[1]) / 1024**2
                    break
    except OSError:
        pass
    return max(1, min(os.cpu_count() or 1, int(available_gb * 0.8 / SCAN_SIFT_CPU_GB_PER_THREAD)))


def _analyze(work: Path, model: str) -> dict[str, float]:
    res = run_colmap(["model_analyzer", "--path", model], work, gpu=False, timeout_s=600)
    out = f"{res.stdout}\n{res.stderr or ''}"  # COLMAP günlüğü stderr'e yazar
    stats: dict[str, float] = {}
    for key, pattern in (
        ("registered", r"Registered (?:images|frames)\s*:\s*([\d.]+)"),
        ("points", r"Points\s*:\s*([\d.]+)"),
        ("track_length", r"Mean track length\s*:\s*([\d.]+)"),
        ("reproj_px", r"Mean reprojection error\s*:\s*([\d.]+)"),
    ):
        m = re.search(pattern, out)
        if m:
            stats[key] = float(m.group(1))
    return stats


def reconstruct_poses(
    work: Path, use_gpu_sift: bool = False, mask_background: bool = True, timeout_s: float = 3600.0
) -> SfmResult:
    """work/images/*.jpg → work/sparse/<n>/. Başarısızsa CalledProcessError ya da RuntimeError."""
    work = Path(work)
    n_images = len(list((work / "images").glob("*.jpg")))
    if n_images < 3:
        raise RuntimeError(f"tarama için kare yok ya da az ({n_images})")
    for stale in ("database.db", "sparse"):
        target = work / stale
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    (work / "sparse").mkdir()
    gpu = "1" if use_gpu_sift else "0"
    seconds: dict[str, float] = {}

    def step(name: str, args: list[str]) -> None:
        t0 = time.perf_counter()
        run_colmap(args, work, gpu=use_gpu_sift or name == "mapper", timeout_s=timeout_s)
        seconds[name] = round(time.perf_counter() - t0, 1)

    extract = [
        "feature_extractor",
        "--database_path",
        "database.db",
        "--image_path",
        "images",
        "--ImageReader.single_camera",
        "1",
        "--ImageReader.camera_model",
        "OPENCV",
        "--FeatureExtraction.use_gpu",
        gpu,
        "--FeatureExtraction.max_image_size",
        str(SCAN_SIFT_MAX_IMAGE),
    ]
    if not use_gpu_sift:
        extract += ["--FeatureExtraction.num_threads", str(_cpu_sift_threads())]
    if mask_background and (work / "masks").is_dir():
        extract += ["--ImageReader.mask_path", "masks"]
    step("features", extract)
    step(
        "matching",
        [
            "sequential_matcher",
            "--database_path",
            "database.db",
            "--FeatureMatching.use_gpu",
            gpu,
            "--SequentialMatching.overlap",
            str(SCAN_MATCH_OVERLAP),
        ],
    )
    step(
        "mapper",
        ["mapper", "--database_path", "database.db", "--image_path", "images", "--output_path", "sparse"],
    )

    models = sorted(
        p for p in (work / "sparse").iterdir() if (p / "images.bin").exists() or (p / "images.txt").exists()
    )
    if not models:
        raise RuntimeError("COLMAP hiçbir kareyi kaydedemedi")
    analyzed = [(m, _analyze(work, str(m.relative_to(work)))) for m in models]
    best, best_stats = max(analyzed, key=lambda ms: ms[1].get("registered", 0))
    result = SfmResult(
        model_dir=best,
        images=n_images,
        registered=int(best_stats.get("registered", 0)),
        points=int(best_stats.get("points", 0)),
        track_length=float(best_stats.get("track_length", 0.0)),
        reproj_px=float(best_stats.get("reproj_px", float("nan"))),
        models=len(models),
        seconds=seconds,
    )
    log.info(
        "tarama pozları: %d/%d kare kayıtlı (%d parça), %d nokta, iz %.1f, yeniden izdüşüm %.2f px, süre %s",
        result.registered,
        result.images,
        result.models,
        result.points,
        result.track_length,
        result.reproj_px,
        seconds,
    )
    return result
