"""Taramanın yoğun noktaları ve nokta başına saç oyu (Faz 2.8). Sahip: Eren.

Nokta, onu gören karelerin (stereo_fusion görünürlüğü) saç maskesine düşme payıyla oylanır. Yalnız gören kareler oy
verir: arkadan bakan kare saçı ön yüze yapıştırmasın. Saç katmanı (hair.py) bu oylardan kurulur. Sonuç yalnız
taramaya bağlıdır; bir kez hesaplanıp taramanın yanında saklanır (load_scan_points).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.pipeline.scan import cache
from app.pipeline.scan.dense import ScanCamera

POINTS_CACHE = "scan_points.npz"  # dense/ altında: yüzey yeniden çıkarılınca onunla silinir
POINTS_VERSION = 1  # aşağıdaki hesap değişince artır: eski kopyalar kullanılmaz
HAIR_VOTE_MIN = 0.5  # nokta, onu gören karelerin en az yarısında saç maskesindeyse saç sayılır


@dataclass
class ScanPoints:
    """Baş maskesiyle süzülmüş yoğun nokta bulutu, COLMAP çerçevesinde."""

    points: np.ndarray  # (N, 3)
    hair: np.ndarray  # (N,) saç oyu [0, 1]; oy veren kare yoksa NaN
    colors: (
        np.ndarray | None
    )  # (N, 3) uint8 nokta rengi (video karelerinden, COLMAP'in ortalaması); yoksa None
    normals: np.ndarray | None = None  # (N, 3) birim, kameralara bakan (stereo_fusion); yoksa None


def hair_votes(
    points: np.ndarray, offsets: np.ndarray, indices: np.ndarray, cams: list[ScanCamera], hair_dir: Path
) -> np.ndarray:
    """(N,) saç oyu; oy veren kare yoksa NaN. offsets, indices: görünürlük (dense.read_visibility, CSR); cams
    görünürlük indeksinin sırasında."""
    import cv2

    from app.pipeline.scan.dense import frame_projection

    point_of = np.repeat(np.arange(len(points)), np.diff(offsets))
    hair_n = np.zeros(len(points))
    view_n = np.zeros(len(points))
    for j, cam in enumerate(cams):
        sel = np.flatnonzero(indices == j)
        if not len(sel):
            continue
        mask = cv2.imread(str(Path(hair_dir) / f"{cam.name}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (cam.height, cam.width):
            continue
        px, ok = frame_projection(points[point_of[sel]], cam)
        pts = point_of[sel][ok]
        xi, yi = np.round(px[ok, 0]).astype(np.int64), np.round(px[ok, 1]).astype(np.int64)
        np.add.at(view_n, pts, 1.0)
        np.add.at(hair_n, pts, (mask[yi, xi] > 127).astype(np.float64))
    return np.where(view_n > 0, hair_n / np.maximum(view_n, 1.0), np.nan)


def _image_ids(model_txt: Path) -> dict[str, int]:
    """Kare adı → COLMAP image_id (görünürlük indeksi bu sıradadır)."""
    ids: dict[str, int] = {}
    for line in (model_txt / "images.txt").read_text(encoding="utf-8").splitlines():
        tok = line.split()
        if len(tok) == 10 and not line.startswith("#") and tok[9].lower().endswith((".jpg", ".jpeg", ".png")):
            ids[tok[9]] = int(tok[0])
    return ids


def _fused_rows(work: Path, points: np.ndarray) -> np.ndarray:
    """head.ply noktalarının fused.ply'deki satırları (görünürlük fused.ply sırasındadır)."""
    index_path = work / "dense" / "head_index.npy"
    if index_path.exists():
        return np.load(index_path)
    # Eski tarama (indeks yazılmadan önce): head.ply, fused.ply'nin satır seçimidir, koordinatlar birebir aynıdır
    import open3d as o3d
    from scipy.spatial import cKDTree

    fused = o3d.io.read_point_cloud(str(work / "dense" / "fused.ply"))
    dist, rows = cKDTree(np.asarray(fused.points)).query(points)
    if float(dist.max()) > 1e-9:
        raise RuntimeError("head.ply fused.ply'de bulunamadı")
    return rows


def _sources_stamp(work: Path) -> str:
    """Noktaların bağlı olduğu dosyaların boyu ve tarihi; biri değişirse saklanan sonuç geçersizdir."""
    from app.pipeline.scan.masks import HAIR_MASK_DIR

    dense, model = work / "dense", work / "sparse_txt"
    files = [dense / "head.ply", dense / "fused.ply.vis", dense / "head_index.npy"]
    files += [model / "images.txt", model / "cameras.txt", *sorted((work / HAIR_MASK_DIR).glob("*.png"))]
    stats = [(path.name, path.stat()) for path in files if path.exists()]
    return json.dumps([POINTS_VERSION, [(name, s.st_size, s.st_mtime_ns) for name, s in stats]])


def load_scan_points(work: Path, cams: list[ScanCamera]) -> ScanPoints:
    """Taramanın noktaları ve saç oyları; ilk çağrıda hesaplanıp dense/POINTS_CACHE'e yazılır, sonra oradan okunur.
    cams: work/sparse_txt'in kameraları."""
    work = Path(work)
    path = work / "dense" / POINTS_CACHE
    kept = cache.read(path, _sources_stamp(work))
    if kept is not None:
        return ScanPoints(kept["points"], kept["hair"], kept.get("colors"), kept.get("normals"))
    scan = _read_scan_points(work, cams)
    arrays = {"points": scan.points, "hair": scan.hair, "colors": scan.colors, "normals": scan.normals}
    # Damga hesaptan sonra alınır: eksik saç maskeleri hesap sırasında yazılır
    cache.write(path, _sources_stamp(work), {name: a for name, a in arrays.items() if a is not None})
    return scan


def _read_scan_points(work: Path, cams: list[ScanCamera]) -> ScanPoints:
    """work/dense/head.ply + görünürlük (dense/fused.ply.vis) + saç maskeleri (yoksa yazılır) → ScanPoints."""
    import open3d as o3d

    from app.pipeline.scan.dense import read_visibility
    from app.pipeline.scan.masks import HAIR_MASK_DIR, write_scan_masks

    head = o3d.io.read_point_cloud(str(work / "dense" / "head.ply"))
    pts = np.asarray(head.points, np.float64)
    if not len(pts):
        raise RuntimeError("tarama nokta bulutu boş ya da okunamadı")
    rows = _fused_rows(work, pts)
    offsets, indices = read_visibility(work / "dense" / "fused.ply.vis")
    counts = offsets[rows + 1] - offsets[rows]
    sub_offsets = np.zeros(len(rows) + 1, np.int64)
    np.cumsum(counts, out=sub_offsets[1:])
    take = np.repeat(offsets[rows] - sub_offsets[:-1], counts) + np.arange(int(sub_offsets[-1]))
    ids = _image_ids(work / "sparse_txt")
    order = sorted((c for c in cams if c.name in ids), key=lambda c: ids[c.name])
    hair_dir = work / HAIR_MASK_DIR
    missing = [c.name for c in order if not (hair_dir / f"{c.name}.png").exists()]
    if missing:
        write_scan_masks(work, names=missing, hair_only=True)
    colors = None
    if head.has_colors() and len(head.colors) == len(pts):
        colors = np.clip(np.round(np.asarray(head.colors) * 255.0), 0, 255).astype(np.uint8)
    normals = None
    if head.has_normals() and len(head.normals) == len(pts):
        normals = np.asarray(head.normals, np.float64)
        normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return ScanPoints(pts, hair_votes(pts, sub_offsets, indices[take], order, hair_dir), colors, normals)
