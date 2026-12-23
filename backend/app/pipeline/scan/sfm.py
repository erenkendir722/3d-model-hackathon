"""Tarama karelerinden kamera pozları: COLMAP SfM (Faz 2.4). Sahip: Eren.

Akış (iş klasöründe, colmap.run_colmap ile):
1. feature_extractor: SIFT, kontrastı artırılmış gri kopyada (frames.GRAY_DIR); koyu saç için eşik düşük, afin
   biçim ve alan havuzlama açık. Kareler aynı videodan: tek kamera, OPENCV modeli (odak, merkez, 2 radyal + 2 teğet).
   Varsayılan olarak yalnız baş ve boyun maskesindeki özellikler kullanılır (`mask_background=True`): pozlar başa
   göre bulunur. Plan arka planın poza yardım edeceğini varsayıyordu (kişi sabitse). Set A'da (10 Aralık) kamera
   başın çevresinde dolaştı ama kişi arka plana göre kımıldadı: arka planla bulunan pozlarda (134/134 kare) yüz
   noktalarının üçgenleme hatası medyanı 19,3 px (burun 25), yalnız başla (93/134 kare, yaw yine −74…+79°)
   4,6 px (burun 5). Yoğun yüzey başa göre tutarlı pozlar ister.
2. matches_importer: çiftler kendimizden (match_pairs): zamanda komşu kareler ve kameranın aynı yöne döndüğü ayrı
   anlar (turlar arası). Yalnız sıralı eşlemede turlar birbirine bağlanmıyor, tarama parçalanabiliyordu.
3. mapper: artımlı SfM. Birden çok parça çıkarsa en çok kare kaydedilen alınır.
   Yerleşmeyen kare kalırsa bu parça, gevşek eşikli ikinci bir mapper geçişiyle büyütülür (_extend).
4. model_analyzer: kayıtlı kare oranı, nokta sayısı, iz uzunluğu ve yeniden izdüşüm hatası raporlanır.

SIFT CPU'dadır (VLFeat, BSD); GPU'daki SiftGPU yalnız ticari olmayan kullanıma açık (THIRD_PARTY_LICENSES.md).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.pipeline.scan.colmap import run_colmap
from app.pipeline.scan.frames import GRAY_DIR, ScanFrame, read_frames, yaw_gap

log = logging.getLogger(__name__)

MATCH_NEAR_S = 1.6  # zamanda bundan yakın kareler eşlenir
MATCH_LOOP_MIN_S = 4.0  # turlar arası çift: zamanda bundan uzak,
MATCH_LOOP_YAW_DEG = 18.0  # kaba yönü bundan yakın (her ikincisi)
PAIRS_FILE = "pairs.txt"
# İkinci geçiş (_extend): kareyi modele alma eşikleri (COLMAP varsayılanı 30 nokta ve %25). Eren'in ilk videosunda kamera
# yön değiştirirken görüntü bulanıklaşıyor, sonraki 10 sn güçlü eşleştiği hâlde (266 çift) dışarıda kalıyordu: 123 → 156 /
# 158 kare, yeniden izdüşüm 1,19 → 1,22 px. Yüz noktaları eski ve eklenen karelerden ayrı ayrı 1,6 mm farkla aynı yere düşüyor.
EXTEND_DIR = "sparse_more"
EXTEND_MIN_INLIERS = 20
EXTEND_MIN_INLIER_RATIO = 0.1
EXTEND_MAX_ERROR_GROWTH = (
    1.25  # izdüşüm hatası bundan çok büyürse eklenen kareler yanlış yerdedir: ilk model kalır
)
SIFT_PEAK_THRESHOLD = 0.002  # COLMAP varsayılanı 0,0067: koyu saçta çok az öznitelik
SIFT_MAX_FEATURES = 10000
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


def match_pairs(frames: list[ScanFrame]) -> list[tuple[str, str]]:
    """Eşlenecek kare çiftleri (dosya adları)."""
    t = np.array([f.t for f in frames])
    yaw = np.array([f.yaw for f in frames])
    i, j = np.triu_indices(len(frames), k=1)
    dt = np.abs(t[j] - t[i])
    loop = (dt > MATCH_LOOP_MIN_S) & (yaw_gap(yaw[i], yaw[j]) <= MATCH_LOOP_YAW_DEG) & ((i + j) % 2 == 0)
    keep = (dt <= MATCH_NEAR_S) | loop
    return [(frames[a].file, frames[b].file) for a, b in zip(i[keep], j[keep], strict=True)]


def _extend(
    work: Path, model: Path, stats: dict[str, float], timeout_s: float
) -> tuple[Path, dict[str, float]]:
    """Modele giremeyen kareleri gevşek eşikle ekler; daha çok kare girmediyse ya da model bozulduysa ilk model."""
    out = work / EXTEND_DIR
    out.mkdir()
    try:
        run_colmap(
            [
                "mapper",
                "--database_path",
                "database.db",
                "--image_path",
                "images",
                "--input_path",
                str(model.relative_to(work)),
                "--output_path",
                EXTEND_DIR,
                "--Mapper.multiple_models",
                "0",
                "--Mapper.abs_pose_min_num_inliers",
                str(EXTEND_MIN_INLIERS),
                "--Mapper.abs_pose_min_inlier_ratio",
                str(EXTEND_MIN_INLIER_RATIO),
            ],
            work,
            gpu=True,
            timeout_s=timeout_s,
        )
        more = _analyze(work, EXTEND_DIR)
    except (OSError, subprocess.SubprocessError):
        log.warning("yerleşmeyen kareler eklenemedi, ilk model kullanılıyor", exc_info=True)
        return model, stats
    grew = more.get("registered", 0) > stats.get("registered", 0)
    sound = more.get("reproj_px", float("inf")) <= EXTEND_MAX_ERROR_GROWTH * stats.get("reproj_px", 0.0)
    log.info("ikinci geçiş: %s → %s, %s", stats, more, "alındı" if grew and sound else "alınmadı")
    return (out, more) if grew and sound else (model, stats)


def reconstruct_poses(work: Path, mask_background: bool = True, timeout_s: float = 7200.0) -> SfmResult:
    """frames.extract_scan_frames'in iş klasörü → work/sparse/<n>/. Başarısızsa CalledProcessError ya da RuntimeError."""
    work = Path(work)
    frames = read_frames(work)
    n_images = len(frames)
    if n_images < 3:
        raise RuntimeError(f"tarama için kare yok ya da az ({n_images})")
    for stale in ("database.db", "sparse", EXTEND_DIR):
        target = work / stale
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    (work / "sparse").mkdir()
    seconds: dict[str, float] = {}

    def step(name: str, args: list[str]) -> None:
        t0 = time.perf_counter()
        run_colmap(args, work, gpu=name == "mapper", timeout_s=timeout_s)
        seconds[name] = round(time.perf_counter() - t0, 1)

    extract = [
        "feature_extractor",
        "--database_path",
        "database.db",
        "--image_path",
        GRAY_DIR,
        "--ImageReader.single_camera",
        "1",
        "--ImageReader.camera_model",
        "OPENCV",
        "--FeatureExtraction.use_gpu",
        "0",
        "--FeatureExtraction.max_image_size",
        str(SCAN_SIFT_MAX_IMAGE),
        "--FeatureExtraction.num_threads",
        str(_cpu_sift_threads()),
        "--SiftExtraction.peak_threshold",
        str(SIFT_PEAK_THRESHOLD),
        "--SiftExtraction.max_num_features",
        str(SIFT_MAX_FEATURES),
        "--SiftExtraction.estimate_affine_shape",
        "1",
        "--SiftExtraction.domain_size_pooling",
        "1",
    ]
    if mask_background and (work / "masks").is_dir():
        extract += ["--ImageReader.mask_path", "masks"]
    step("features", extract)
    pairs = match_pairs(frames)
    (work / PAIRS_FILE).write_text("".join(f"{a} {b}\n" for a, b in pairs), encoding="utf-8")
    step(
        "matching",
        [
            "matches_importer",
            "--database_path",
            "database.db",
            "--match_list_path",
            PAIRS_FILE,
            "--match_type",
            "pairs",
            "--FeatureMatching.use_gpu",
            "0",
            "--FeatureMatching.num_threads",
            str(min(os.cpu_count() or 1, 16)),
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
    if best_stats.get("registered", 0) < n_images:
        t0 = time.perf_counter()
        best, best_stats = _extend(work, best, best_stats, timeout_s)
        seconds["extend"] = round(time.perf_counter() - t0, 1)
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
