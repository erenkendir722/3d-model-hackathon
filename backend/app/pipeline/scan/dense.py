"""Tarama karelerinden yoğun yüzey: COLMAP MVS + Poisson (Faz 2.5, ilk yol). Sahip: Eren.

Akış (iş klasöründe):
0. surface_model: poz karelerinin hepsi değil, kamera yolunda eşit açı aralıklı ve net olanları.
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
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.pipeline.scan.colmap import run_colmap

log = logging.getLogger(__name__)

# Set A (10 Aralık): 134 kare, 2000 px ve kare başına 20 kaynakla PatchMatch 96 dk sürdü. İkinci çekimde 128 kare,
# 1280 px ve 10 kaynakla 50 dk.
SCAN_DENSE_MAX_IMAGE = 1280
# Yüzey kareleri (surface_model): kamera yolunda SURFACE_STEP_DEG'de bir; sayı bu sınırlara çekilir.
SURFACE_STEP_DEG = 8.0
SURFACE_MIN_FRAMES = 60
SURFACE_MAX_FRAMES = 150
SCAN_MVS_SOURCES = 10  # PatchMatch'te referans kare başına kaynak kare (COLMAP varsayılanı 20)
# Birleştirme (COLMAP varsayılanı 5 kare, 10°). Saç pürüzlüdür: derinlik haritalarının normali kareden kareye 10°'den çok
# oynuyor, nokta atılıyordu. Eren'in ikinci taramasında 3 kare ve 25° ile saç yüzeyi 912 → 1187 cm², saç katmanının
# fotoğraf silüetine ortalama uzaklığı 2,7 → 2,3 mm; nokta gürültüsü 0,4 → 0,7 mm'ye çıkıyor, katman onu düzleştiriyor.
SCAN_FUSION_MIN_PIXELS = 3
SCAN_FUSION_MAX_NORMAL_DEG = 25
SCAN_MASK_VOTE = 0.6
SCAN_MASK_MIN_VIEWS = 3
SCAN_POISSON_DEPTH = 10
SCAN_POISSON_TRIM = 7
# Görüş alanı payı (fov_bounds): kadraj sınırının normalize koordinatlarda her yana bu oranda genişletilmesi.
# Kenardaki nokta, sınır örneklemesinin kaba kalmasıyla kaybolmasın; asıl kadraj denetimi izdüşümden sonra.
FOV_MARGIN = 0.02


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


def fov_bounds(cam: ScanCamera, margin: float = FOV_MARGIN) -> tuple[float, float, float, float]:
    """Kadrajın bozulması giderilmiş normalize koordinatlardaki sınırı (x0, x1, y0, y1), her yana `margin` payıyla:
    görüntü kenarındaki piksellerin karşılığı. OPENCV bozulma polinomu bu bölgenin dışında tek değerli değildir
    (ör. k1 < 0'da yarıçap büyüdükçe izdüşüm geri döner): kadrajın çok dışındaki nokta kadraja katlanabilir."""
    import cv2

    n = 65
    xs, ys = np.linspace(0.0, cam.width - 1.0, n), np.linspace(0.0, cam.height - 1.0, n)
    border = np.concatenate(
        [
            np.stack([xs, np.zeros(n)], axis=1),
            np.stack([xs, np.full(n, cam.height - 1.0)], axis=1),
            np.stack([np.zeros(n), ys], axis=1),
            np.stack([np.full(n, cam.width - 1.0), ys], axis=1),
        ]
    )
    und = cv2.undistortPoints(border.reshape(-1, 1, 2), cam.K, cam.dist).reshape(-1, 2)
    x0, x1 = float(und[:, 0].min()), float(und[:, 0].max())
    y0, y1 = float(und[:, 1].min()), float(und[:, 1].max())
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    return x0 - mx, x1 + mx, y0 - my, y1 + my


def frame_projection(points: np.ndarray, cam: ScanCamera) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) dünya noktası → (N, 2) piksel (OPENCV bozulmasıyla) ve (N,) kadrajda mı.

    Kadrajda sayılmak için nokta kameranın önünde, sonlu ve görüş alanında (fov_bounds) olmalı, izdüşümü de
    görüntünün içine düşmeli. Görüş alanı izdüşümden önce denetlenir: bozulma polinomu dışarıdaki noktayı kadraja
    katlamasın, sonlu olmayan değer de üretmesin. Kadrajda olmayan noktaların pikseli NaN."""
    import cv2

    pts = np.asarray(points, np.float64).reshape(-1, 3)
    px = np.full((len(pts), 2), np.nan)
    norm = np.full((len(pts), 2), np.nan)
    finite = np.isfinite(pts).all(axis=1)
    cam_pts = np.full((len(pts), 3), np.nan)
    cam_pts[finite] = pts[finite] @ cam.R.T + cam.t
    with np.errstate(invalid="ignore"):
        ok = finite & (cam_pts[:, 2] > 1e-6)
    norm[ok] = cam_pts[ok, :2] / cam_pts[ok, 2:3]
    x0, x1, y0, y1 = fov_bounds(cam)
    with np.errstate(invalid="ignore"):
        ok &= (norm[:, 0] >= x0) & (norm[:, 0] <= x1) & (norm[:, 1] >= y0) & (norm[:, 1] <= y1)
    if ok.any():
        rays = np.concatenate([norm[ok], np.ones((int(ok.sum()), 1))], axis=1)
        proj, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), cam.K, cam.dist)
        px[ok] = proj.reshape(-1, 2)
    with np.errstate(invalid="ignore"):
        ok &= (
            np.isfinite(px).all(axis=1)
            & (px[:, 0] >= -0.5)
            & (px[:, 0] < cam.width - 0.5)
            & (px[:, 1] >= -0.5)
            & (px[:, 1] < cam.height - 0.5)
        )
    px[~ok] = np.nan
    return px, ok


def read_visibility(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """COLMAP stereo_fusion görünürlük dosyası (fused.ply.vis) → CSR: (N + 1,) başlangıç ve (E,) kare indeksi.
    i. noktayı gören kareler indices[offsets[i]:offsets[i + 1]]. Kare indeksi yoğun çalışma alanındaki kayıtlı
    karelerin kimlik (image_id) sırasıdır (Set A'da derinlik haritalarıyla doğrulandı: noktaların %97'si o karenin
    derinliğinde, ad sırasında %93)."""
    raw = np.fromfile(path, dtype=np.uint8)
    n = int(np.frombuffer(raw[:8].tobytes(), "<u8")[0])
    arr = np.frombuffer(raw[8:].tobytes(), "<u4")
    counts = np.empty(n, np.int64)
    starts = np.empty(n, np.int64)
    pos = 0
    for i in range(n):
        c = int(arr[pos])
        counts[i], starts[i] = c, pos + 1
        pos += 1 + c
    if pos != len(arr):
        raise ValueError(f"görünürlük dosyası beklenen uzunlukta değil ({pos} / {len(arr)})")
    offsets = np.zeros(n + 1, np.int64)
    np.cumsum(counts, out=offsets[1:])
    take = np.repeat(starts - offsets[:-1], counts) + np.arange(int(offsets[-1]))
    return offsets, arr[take].astype(np.int64)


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
        px, inside = frame_projection(points, cam)
        idx = np.flatnonzero(inside)
        xi, yi = np.round(px[idx, 0]).astype(np.int64), np.round(px[idx, 1]).astype(np.int64)
        in_frame[idx] += 1
        in_mask[idx] += mask[yi, xi] > 127
    return in_frame, in_mask


def surface_frames(axes: np.ndarray, sharpness: np.ndarray) -> list[int]:
    """Yüzey için kareler. axes: (N, 3) zaman sırasıyla kameraların bakış yönü. Yol boyunca eşit açı aralıkları; her
    aralığın orta %70'inden en net kare."""
    if len(axes) < 2:
        return list(range(len(axes)))
    turn = np.degrees(np.arccos(np.clip((axes[1:] * axes[:-1]).sum(axis=1), -1.0, 1.0)))
    path = np.concatenate([[0.0], np.cumsum(turn)])
    n = int(np.clip(round(path[-1] / SURFACE_STEP_DEG) + 1, SURFACE_MIN_FRAMES, SURFACE_MAX_FRAMES))
    if n >= len(axes):
        return list(range(len(axes)))
    step = path[-1] / (n - 1)
    picked = set()
    for at in np.linspace(0.0, path[-1], n):
        off = np.abs(path - at)
        near = np.flatnonzero(off <= max(0.35 * step, float(off.min())))
        picked.add(int(near[np.argmax(sharpness[near])]))
    return sorted(picked)


def head_sharpness(work: Path, name: str) -> float:
    """Baş maskesinin içindeki ayrıntı, başın kontrastına oranla; maske ya da kare yoksa 0."""
    import cv2

    gray = cv2.imread(str(work / "images" / name), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    mask = cv2.imread(str(work / "masks" / f"{name}.png"), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if gray is None or mask is None or gray.shape != mask.shape:
        return 0.0
    head = mask > 127
    inner = cv2.erode(head.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if not inner.any():
        return 0.0
    detail = cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.CV_32F)[inner]
    return float(detail.std() / max(float(gray[head].std()), 1.0))


def surface_model(work: Path, model_dir: Path) -> Path:
    """Poz modelinden yalnız yüzey karelerini taşıyan alt model: work/sparse_surface. Kare azsa model aynen kalır."""
    from concurrent.futures import ThreadPoolExecutor

    work = Path(work)
    rel = str(Path(model_dir).resolve().relative_to(work.resolve()))
    for name in ("sparse_all_txt", "sparse_surface"):
        shutil.rmtree(work / name, ignore_errors=True)
        (work / name).mkdir()
    run_colmap(
        ["model_converter", "--input_path", rel, "--output_path", "sparse_all_txt", "--output_type", "TXT"],
        work,
        gpu=False,
    )
    cams = sorted(
        read_text_model(work / "sparse_all_txt"), key=lambda c: c.name
    )  # ad = kare numarası: zaman sırası
    with ThreadPoolExecutor(8) as pool:
        sharp = np.array(list(pool.map(lambda c: head_sharpness(work, c.name), cams)))
    picked = set(surface_frames(np.stack([c.R[2] for c in cams]), sharp))
    log.info("yüzey kareleri: %d / %d", len(picked), len(cams))
    drop = [c.name for i, c in enumerate(cams) if i not in picked]
    if not drop:
        return Path(model_dir)
    (work / "surface_drop.txt").write_text("".join(f"{n}\n" for n in drop), encoding="utf-8")
    run_colmap(
        [
            "image_deleter",
            "--input_path",
            rel,
            "--output_path",
            "sparse_surface",
            "--image_names_path",
            "surface_drop.txt",
        ],
        work,
        gpu=False,
    )
    return work / "sparse_surface"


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
            "--StereoFusion.min_num_pixels",
            str(SCAN_FUSION_MIN_PIXELS),
            "--StereoFusion.max_normal_error",
            str(SCAN_FUSION_MAX_NORMAL_DEG),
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
    np.save(work / "dense" / "head_index.npy", np.flatnonzero(keep))  # head.ply → fused.ply(.vis) satırı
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
