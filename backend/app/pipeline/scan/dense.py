"""Tarama karelerinden yoğun yüzey: COLMAP MVS + Poisson (Faz 2.5, ilk yol). Sahip: Eren.

Akış (iş klasöründe):
1. image_undistorter: poz modelinin kareleri bozulmasız ve SCAN_DENSE_MAX_IMAGE uzun kenarda (dense/).
2. patch_match_stereo (CUDA): kare başına derinlik ve normal haritası, geometrik tutarlılıkla.
3. stereo_fusion: derinlik haritalarından nokta bulutu (dense/fused.ply).
4. Baş maskesiyle süzme (bizim kodumuz): nokta, kadrajına düştüğü karelerin en az SCAN_MASK_VOTE'unda baş ve
   boyun maskesinin içindeyse kalır (en az SCAN_MASK_MIN_VIEWS karede). Maskeler orijinal (bozulmalı) karelerde;
   noktalar OPENCV kamera modeliyle o karelere izdüşürülür. Silüet oylaması arka planı ve gövdeyi atar.
   Maskeyi COLMAP'in birleştirmesine vermemek bilinçli: o, maskelerin de bozulması giderilmiş geometriye
   çevrilmesini ister.
5. poisson_mesher: süzülmüş buluttan su geçirmez yüzey (dense/head_poisson.ply).
Ölçek COLMAP çerçevesindedir (metre değil); FLAME'e hizalama 2.6'da.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.pipeline.scan.colmap import run_colmap

log = logging.getLogger(__name__)

# Set A (10 Aralık): 134 kare, 2000 px ve kare başına 20 kaynakla PatchMatch 96 dk sürdü. 1600 px ve 10 kaynak.
SCAN_DENSE_MAX_IMAGE = 1600
SCAN_MVS_SOURCES = 10  # PatchMatch'te referans kare başına kaynak kare (COLMAP varsayılanı 20)
SCAN_MASK_VOTE = 0.6
SCAN_MASK_MIN_VIEWS = 3
SCAN_POISSON_DEPTH = 10
SCAN_POISSON_TRIM = 7


@dataclass
class ScanCamera:
    name: str
    R: np.ndarray  # (3, 3) dünya → kamera
    t: np.ndarray  # (3,)
    K: np.ndarray  # (3, 3)
    dist: np.ndarray  # (4,) OPENCV: k1, k2, p1, p2
    width: int
    height: int


@dataclass
class DenseResult:
    fused_points: int
    kept_points: int
    mesh_vertices: int
    mesh_faces: int
    mesh_path: Path
    seconds: dict[str, float] = field(default_factory=dict)


def _quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    q = np.array([qw, qx, qy, qz], np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def read_text_model(model_txt: Path) -> list[ScanCamera]:
    """COLMAP metin modeli (cameras.txt, images.txt) → kayıtlı kare başına kamera. Kamera modeli OPENCV,
    PINHOLE ya da SIMPLE_RADIAL olabilir (öteki modeller desteklenmez, ValueError)."""
    intr: dict[int, tuple[np.ndarray, np.ndarray, int, int]] = {}
    for line in (model_txt / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        tok = line.split()
        cam_id, model, w, h = int(tok[0]), tok[1], int(tok[2]), int(tok[3])
        p = [float(v) for v in tok[4:]]
        if model == "OPENCV":
            fx, fy, cx, cy, k1, k2, p1, p2 = p[:8]
        elif model == "PINHOLE":
            (fx, fy, cx, cy), k1, k2, p1, p2 = p[:4], 0.0, 0.0, 0.0, 0.0
        elif model == "SIMPLE_RADIAL":
            (fx, cx, cy, k1), k2, p1, p2 = p[:4], 0.0, 0.0, 0.0
            fy = fx
        else:
            raise ValueError(f"desteklenmeyen kamera modeli: {model}")
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
        intr[cam_id] = (K, np.array([k1, k2, p1, p2], np.float64), w, h)
    cams: list[ScanCamera] = []
    lines = [
        ln
        for ln in (model_txt / "images.txt").read_text(encoding="utf-8").splitlines()
        if not ln.startswith("#")
    ]
    for line in lines:
        tok = line.split()
        if len(tok) != 10 or not tok[9].lower().endswith((".jpg", ".jpeg", ".png")):
            continue  # nokta satırı (x, y, nokta kimliği üçlüleri)
        qw, qx, qy, qz, tx, ty, tz = (float(v) for v in tok[1:8])
        K, dist, w, h = intr[int(tok[8])]
        cams.append(ScanCamera(tok[9], _quat_to_rot(qw, qx, qy, qz), np.array([tx, ty, tz]), K, dist, w, h))
    return cams


def mask_votes(points: np.ndarray, cams: list[ScanCamera], mask_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """(N,) nokta başına: kadrajına düştüğü kare sayısı ve bunların kaçında maskenin içinde."""
    import cv2

    in_frame = np.zeros(len(points), np.int32)
    in_mask = np.zeros(len(points), np.int32)
    for cam in cams:
        path = mask_dir / f"{cam.name}.png"
        if not path.exists():
            continue
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (cam.height, cam.width):
            continue
        cam_pts = points @ cam.R.T + cam.t
        front = cam_pts[:, 2] > 1e-6
        rvec, _ = cv2.Rodrigues(cam.R)
        px, _ = cv2.projectPoints(points[front].astype(np.float64), rvec, cam.t, cam.K, cam.dist)
        px = px.reshape(-1, 2)
        xi, yi = np.round(px[:, 0]).astype(np.int64), np.round(px[:, 1]).astype(np.int64)
        inside = (xi >= 0) & (xi < cam.width) & (yi >= 0) & (yi < cam.height)
        idx = np.flatnonzero(front)[inside]
        in_frame[idx] += 1
        in_mask[idx] += mask[yi[inside], xi[inside]] > 127
    return in_frame, in_mask


def dense_surface(work: Path, model_dir: Path, timeout_s: float = 7200.0) -> DenseResult:
    """work/images + model_dir (poz modeli) → work/dense/head_poisson.ply. Hata olursa istisna."""
    import open3d as o3d

    work = Path(work)
    rel_model = str(Path(model_dir).resolve().relative_to(work.resolve()))
    seconds: dict[str, float] = {}

    def step(name: str, args: list[str]) -> None:
        t0 = time.perf_counter()
        run_colmap(args, work, gpu=True, timeout_s=timeout_s)
        seconds[name] = round(time.perf_counter() - t0, 1)

    step(
        "undistort",
        [
            "image_undistorter",
            "--image_path",
            "images",
            "--input_path",
            rel_model,
            "--output_path",
            "dense",
            "--output_type",
            "COLMAP",
            "--max_image_size",
            str(SCAN_DENSE_MAX_IMAGE),
        ],
    )
    cfg = work / "dense" / "stereo" / "patch-match.cfg"
    if cfg.exists():  # kaynak sayısı: "__auto__, 20" → SCAN_MVS_SOURCES
        lines = cfg.read_text(encoding="utf-8").splitlines()
        cfg.write_text(
            "\n".join(f"__auto__, {SCAN_MVS_SOURCES}" if ln.startswith("__auto__") else ln for ln in lines)
            + "\n",
            encoding="utf-8",
        )
    step(
        "patch_match",
        [
            "patch_match_stereo",
            "--workspace_path",
            "dense",
            "--workspace_format",
            "COLMAP",
            "--PatchMatchStereo.geom_consistency",
            "1",
        ],
    )
    step(
        "fusion",
        [
            "stereo_fusion",
            "--workspace_path",
            "dense",
            "--workspace_format",
            "COLMAP",
            "--input_type",
            "geometric",
            "--output_path",
            "dense/fused.ply",
        ],
    )
    (work / "sparse_txt").mkdir(exist_ok=True)
    run_colmap(
        ["model_converter", "--input_path", rel_model, "--output_path", "sparse_txt", "--output_type", "TXT"],
        work,
        gpu=False,
    )
    t0 = time.perf_counter()
    cloud = o3d.io.read_point_cloud(str(work / "dense" / "fused.ply"))
    pts = np.asarray(cloud.points, np.float64)
    cams = read_text_model(work / "sparse_txt")
    in_frame, in_mask = mask_votes(pts, cams, work / "masks")
    keep = (in_frame >= SCAN_MASK_MIN_VIEWS) & (in_mask >= SCAN_MASK_VOTE * np.maximum(in_frame, 1))
    head = cloud.select_by_index(np.flatnonzero(keep))
    o3d.io.write_point_cloud(str(work / "dense" / "head.ply"), head)
    seconds["mask_filter"] = round(time.perf_counter() - t0, 1)
    step(
        "poisson",
        [
            "poisson_mesher",
            "--input_path",
            "dense/head.ply",
            "--output_path",
            "dense/head_poisson.ply",
            "--PoissonMeshing.depth",
            str(SCAN_POISSON_DEPTH),
            "--PoissonMeshing.trim",
            str(SCAN_POISSON_TRIM),
        ],
    )
    mesh = o3d.io.read_triangle_mesh(str(work / "dense" / "head_poisson.ply"))
    result = DenseResult(
        fused_points=len(pts),
        kept_points=int(keep.sum()),
        mesh_vertices=len(mesh.vertices),
        mesh_faces=len(mesh.triangles),
        mesh_path=work / "dense" / "head_poisson.ply",
        seconds=seconds,
    )
    log.info(
        "tarama yüzeyi: %d nokta → başta %d; Poisson %d vertex / %d üçgen; süre %s",
        result.fused_points,
        result.kept_points,
        result.mesh_vertices,
        result.mesh_faces,
        seconds,
    )
    return result
