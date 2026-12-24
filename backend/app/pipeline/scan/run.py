"""Videodan hazır tarama klasörü, tek çağrıda (`make scan`). Sahip: Eren.

Sıra: kareler (frames) → maskeler (masks) → kamera pozları (sfm) → yoğun yüzey (dense) → yüz noktaları ve kapsama
(align). Biten adım STATE_FILE'a yazılır: yarıda kalan tarama aynı komutla kaldığı adımdan sürer. Uygulama çıkan
klasörü yüklenen videodan tanır (find_scan) ve saçı oradan alır (hair.scan_hair).
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

STATE_FILE = "scan.json"
SCAN_GLOB = f"*/_tarama/*/{STATE_FILE}"  # kök (Settings.scan_root) altında: <kisi>/_tarama/<ad>
# Adım → ürettikleri. Adım yeniden koşarken kendisinin ve sonrakilerin çıktısı silinir; klasördeki başka şeye dokunulmaz.
STEPS: dict[str, tuple[str, ...]] = {
    "frames": ("images", "gray", "frames.json"),
    "masks": ("masks", "masks_hair"),
    "poses": ("database.db", "database.db-shm", "database.db-wal", "sparse", "sparse_more", "pairs.txt"),
    "surface": ("sparse_all_txt", "sparse_surface", "surface_drop.txt", "sparse_txt", "dense"),
    "check": ("landmarks3d.npz", "video_frames.npz"),
}
MIN_REGISTERED = 0.8  # karelerin bundan azı yerleştiyse uyarı
MAX_VIEW_GAP_DEG = 45.0  # başın çevresinde kamerasız kalan en büyük açı bundan büyükse uyarı
# Kameraların en yüksek %5'i bundan alçaksa tepe görünmüyordur. Eren'in ilk videosunda 8° (tepenin %74'ü tarandı),
# yukarıdan tur atılan ikincisinde 30° (%100).
MIN_TOP_ELEVATION_DEG = 20.0


class ScanError(RuntimeError):
    """Kullanıcıya gösterilecek Türkçe hata."""


def _clear(work: Path, names: tuple[str, ...]) -> None:
    for name in names:
        path = work / name
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def fingerprint(video: Path) -> str:
    """Videonun içeriğinin özeti: dosya yeniden kopyalansa da aynı kalır."""
    with video.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def find_scan(video: Path, root: Path) -> Path | None:
    """Bu videonun bitmiş taramasının klasörü (birden çoksa en son biten); yoksa None.

    Video dosyasının içeriği birebir aynı olmalı: kırpılmış ya da yeniden kodlanmış kopyanın taraması yok sayılır.
    Benzerliğe bakılmaz, çünkü yanlış eşleşme modele başka birinin saçını takar."""
    done: list[tuple[float, str, Path]] = []
    for path in Path(root).glob(SCAN_GLOB):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if all(name in state["steps"] for name in STEPS):
                done.append((path.stat().st_mtime, state["video"], path.parent))
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("tarama durumu okunamadı, atlandı: %s", path)
    if not done:
        return None
    source = fingerprint(Path(video))
    return max(((at, work) for at, of, work in done if of == source), default=(0.0, None))[1]


def view_gap(azimuth: np.ndarray) -> tuple[float, float]:
    """(en büyük boşluk, boşluğun ortasının yönü), derece; yön −180…180, + kişinin sağı, ±180 arka."""
    if not len(azimuth):
        return 360.0, 180.0
    a = np.sort(np.asarray(azimuth, np.float64) % 360.0)
    gaps = np.diff(np.concatenate([a, a[:1] + 360.0]))
    k = int(np.argmax(gaps))
    return float(gaps[k]), float((a[k] + gaps[k] / 2.0 + 180.0) % 360.0 - 180.0)


def _side(yaw: float) -> str:
    if abs(yaw) > 135.0:
        return "arkası"
    if abs(yaw) < 45.0:
        return "önü"
    return "sağ yanı" if yaw > 0 else "sol yanı"


def _check(work: Path) -> dict[str, Any]:
    """Yüz noktaları (önbelleğe) ve kameraların baş çevresindeki dağılımı; ortalama FLAME yüzüne göre."""
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.scan.align import align_landmarks, scan_landmarks_cached
    from app.pipeline.scan.dense import read_text_model

    flame = load_flame_data()
    cams = read_text_model(work / "sparse_txt")
    al = align_landmarks(scan_landmarks_cached(work, cams), flame.v_template, flame.faces)
    centers = al.scale * np.stack([-c.R.T @ c.t for c in cams]) @ al.R.T + al.t
    rel = centers - flame.v_template.mean(axis=0)
    gap, at = view_gap(np.degrees(np.arctan2(-rel[:, 0], rel[:, 2])))
    elevation = np.degrees(np.arcsin(rel[:, 1] / np.linalg.norm(rel, axis=1)))
    return {
        "face_residual_mm": round(al.residual_mm, 2),
        "view_gap_deg": round(gap, 1),
        "view_gap_at": round(at, 1),
        "elevation_deg": [round(float(v), 1) for v in np.percentile(elevation, [5, 95])],
    }


def _store_for_app(work: Path, video: Path) -> None:
    """Uygulamanın her modelde kullandığı, yalnız taramaya ya da videoya bağlı sonuçlar (cache.py). Yazılamazsa tarama
    yine geçerlidir: ilk model onları kendisi hesaplar."""
    from app.config import get_settings
    from app.pipeline.scan import cache
    from app.pipeline.scan.dense import read_text_model
    from app.pipeline.scan.points import load_scan_points

    try:
        load_scan_points(work, read_text_model(work / "sparse_txt"))
        cache.video_frames(work, video, max(1, get_settings().video_max_frames))
    except Exception:
        log.exception("ara sonuçlar saklanamadı; ilk modelde hesaplanacak")


def _warnings(state: dict[str, Any]) -> list[str]:
    out = []
    poses, check = state["steps"]["poses"], state["steps"]["check"]
    if poses["registered"] < MIN_REGISTERED * poses["images"]:
        out.append(
            f"Karelerin yalnız {poses['registered']}/{poses['images']} kadarı yerleşti: tarama eksik olabilir."
        )
    if check["view_gap_deg"] > MAX_VIEW_GAP_DEG:
        out.append(
            f"Başın {_side(check['view_gap_at'])} taranamadı ({check['view_gap_deg']:.0f}° boşluk): "
            "orası tahminle dolar. Tam tur atan, yavaş bir video gerekir."
        )
    if check["elevation_deg"][1] < MIN_TOP_ELEVATION_DEG:
        out.append("Başın tepesi yukarıdan görünmüyor. Videoda yaklaşık 45° yukarıdan bir tur daha gerekir.")
    return out


def run_scan(
    video: Path, work: Path, restart: bool = False, say: Callable[[str], None] = log.info
) -> dict[str, Any]:
    """Taramayı çıkarır, durumu döndürür (STATE_FILE ile aynı; `warnings` Türkçe). Beklenen sorunlarda ScanError."""
    from app.pipeline.scan import dense, frames, masks, sfm
    from app.pipeline.scan.colmap import colmap_status

    video, work = Path(video), Path(work)
    if not video.is_file():
        raise ScanError(f"Video bulunamadı: {video}")
    source = fingerprint(video)
    state: dict[str, Any] = {"video": source, "steps": {}}
    if (work / STATE_FILE).exists() and not restart:
        state = json.loads((work / STATE_FILE).read_text(encoding="utf-8"))
        if state["video"] != source:
            raise ScanError(
                "Bu klasörde başka bir videonun taraması var. Baştan başlatmak için BASTAN=1 verin."
            )
    elif not (work / STATE_FILE).exists() and any(
        (work / name).exists() for names in STEPS.values() for name in names
    ):
        raise ScanError(
            "Klasörde bu komutla yapılmamış bir tarama var; üstüne yazılmadı. Başka klasör verin."
        )
    status = colmap_status(gpu=True)
    if not status.ok:
        raise ScanError(f"COLMAP çalışmıyor: {status.detail}")
    work.mkdir(parents=True, exist_ok=True, mode=0o700)

    def save() -> None:
        (work / STATE_FILE).write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")

    save()

    def do_frames() -> dict[str, Any]:
        got = frames.extract_scan_frames(video, work)
        if not any(f.face for f in got):
            raise ScanError("Videoda yüz bulunamadı: tarama kafaya hizalanamaz.")
        return {"selected": len(got)}

    def do_poses() -> dict[str, Any]:
        res = sfm.reconstruct_poses(work)
        return {
            "model": str(res.model_dir.relative_to(work)),
            "images": res.images,
            "registered": res.registered,
            "models": res.models,
            "reproj_px": res.reproj_px,
        }

    def do_surface() -> dict[str, Any]:
        model = dense.surface_model(work, work / state["steps"]["poses"]["model"])
        res = dense.dense_surface(work, model, timeout_s=4 * 3600.0)
        return {"head_points": res.kept_points, "mesh_vertices": res.mesh_vertices}

    def do_check() -> dict[str, Any]:
        result = _check(work)
        _store_for_app(work, video)
        return result

    actions: dict[str, tuple[str, Callable[[], dict[str, Any]]]] = {
        "frames": ("kareler seçiliyor", do_frames),
        "masks": ("maskeler çıkarılıyor", lambda: dict(masks.write_scan_masks(work))),
        "poses": ("kamera konumları bulunuyor", do_poses),
        "surface": ("yüzey çıkarılıyor (en uzun adım)", do_surface),
        "check": ("tarama denetleniyor", do_check),
    }
    names = list(STEPS)
    for i, name in enumerate(names):
        label, action = actions[name]
        if name in state["steps"]:
            say(f"[{i + 1}/{len(names)}] {label}: hazır, atlandı")
            continue
        for later in names[i:]:
            state["steps"].pop(later, None)
            _clear(work, STEPS[later])
        say(f"[{i + 1}/{len(names)}] {label}")
        t0 = time.perf_counter()
        result = action()
        state["steps"][name] = {**result, "seconds": round(time.perf_counter() - t0, 1)}
        save()
        say(f"      bitti: {state['steps'][name]}")
    state["warnings"] = _warnings(state)
    save()
    return state
