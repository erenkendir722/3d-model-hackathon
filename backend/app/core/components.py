"""Bileşen denetimi: /api/health ve make doctor (scripts/doctor.py) aynı kaynağı kullanır. Sahip: Eren.

Hackathonda FLAME ya da YOLO-pose eksikken akış sessizce yedeğe düşüyordu: yer tutucu kafa, düşen profil
(docs/benzerlik_plani.md Faz 0.4). Bu modül eksikleri iş başlamadan söyler.

- Hafif denetim (`deep=False`): dosyalar, ayarlar ve paketlerin kurulu olup olmadığı. Model yüklemez, paket
  içe aktarmaz; /api/health her sayfa açılışında çağırır.
- Derin denetim (`deep=True`, yalnız make doctor): modelleri gerçekten yükler. Bozuk ya da yanlış dosyayı da
  yakalar (ör. FLAME yerine Hugging Face aynasındaki generic_model.pkl'den kurulmuş önbellek).

Anahtarlar sözleşmedir: docs/api.md ve frontend/src/api/types.ts (ComponentKey) ile aynı.
Hepsi zorunludur: biri eksikse akış çalışır ama yedek yola düşer ve model kişiye daha az benzer.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.config import REPO_ROOT, get_settings

log = logging.getLogger(__name__)

COMPONENT_KEYS = ("pipeline", "flame", "mediapipe", "ultralytics", "yolo_pose", "yolo_seg")
# make setup-pipeline: akışın içe aktardığı ağır paketler (modül adı)
PIPELINE_PACKAGES = ("torch", "cv2", "mediapipe", "open3d", "scipy", "trimesh", "xatlas")
MEDIAPIPE_FILES = ("face_landmarker.task", "selfie_multiclass_256x256.tflite")
# flame/model.py _flame_pkl_rank: 0 = FLAME 2023 Open, 1 = FLAME 2023; 2 = generic_model (HF aynası)
OFFICIAL_FLAME_RANKS = (0, 1)


@dataclass(frozen=True)
class ComponentCheck:
    key: str  # COMPONENT_KEYS
    ok: bool
    detail: str  # Türkçe: kullanılan dosya; eksikse neden ve çözüm


def check_components(deep: bool = False) -> list[ComponentCheck]:
    """COMPONENT_KEYS sırasıyla sonuçlar. Hata fırlatmaz: bir denetim çökerse o bileşen eksik sayılır."""
    checks: list[tuple[str, Callable[[], ComponentCheck]]] = [
        ("pipeline", _check_pipeline),
        ("flame", lambda: _check_flame(deep)),
        ("mediapipe", lambda: _check_mediapipe(deep)),
        ("ultralytics", _check_ultralytics),
        ("yolo_pose", lambda: _check_yolo("yolo_pose", "best_pose.pt", deep)),
        ("yolo_seg", lambda: _check_yolo("yolo_seg", "best_seg.pt", deep)),
    ]
    out: list[ComponentCheck] = []
    for key, check in checks:
        try:
            out.append(check())
        except Exception as exc:
            log.exception("bileşen denetlenemedi: %s", key)
            out.append(ComponentCheck(key, False, f"denetlenemedi: {exc}"))
    return out


def installed(module: str) -> bool:
    """Paket kurulu mu? İçe aktarmaz (find_spec)."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _rel(path: Path) -> str:
    """Depo köküne göre yol: çıktıda kullanıcının ev dizini görünmesin."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _check_pipeline() -> ComponentCheck:
    missing = [m for m in PIPELINE_PACKAGES if not installed(m)]
    if missing:
        return ComponentCheck("pipeline", False, f"eksik paket: {', '.join(missing)} (make setup-pipeline)")
    return ComponentCheck("pipeline", True, ", ".join(PIPELINE_PACKAGES))


def _check_flame(deep: bool) -> ComponentCheck:
    settings = get_settings()
    if not settings.enable_fitting:
        return ComponentCheck("flame", False, "BURUN_ENABLE_FITTING=false: oturtma kapalı")
    from app.pipeline.flame.model import _find_flame_pkl, _flame_pkl_rank

    flame_dir = settings.assets_dir / "flame"
    pkl = _find_flame_pkl(flame_dir)
    cache = flame_dir / "flame_cached.npz"
    if pkl is None and not cache.is_file():
        return ComponentCheck(
            "flame",
            False,
            f"{_rel(flame_dir)}/flame2023_Open.pkl yok (kayıtlı indirme: assets/flame/README.md)",
        )
    if pkl is not None and _flame_pkl_rank(pkl) not in OFFICIAL_FLAME_RANKS:
        return ComponentCheck(
            "flame", False, f"yalnız {pkl.name} var (Hugging Face aynası); resmi FLAME 2023 Open gerekir"
        )
    detail = pkl.name if pkl is not None else f"{cache.name} (önbellek)"
    if not deep:
        return ComponentCheck("flame", True, detail)
    from app.pipeline.flame.embedding import load_mp_flame_embedding
    from app.pipeline.flame.model import load_flame_data, load_flame_model

    data = load_flame_data()  # önbellek eski ya da yoksa .pkl'den kurar (açılıştaki ısınmayla aynı)
    if _flame_pkl_rank(Path(data.source_name)) not in OFFICIAL_FLAME_RANKS:
        return ComponentCheck(
            "flame", False, f"önbellek {data.source_name} dosyasından kurulmuş; resmi FLAME gerekir"
        )
    emb = load_mp_flame_embedding()
    load_flame_model(device="cpu")
    return ComponentCheck(
        "flame",
        True,
        f"{data.source_name}: {len(data.v_template)} vertex, {len(emb.mp_indices)} gömülü nokta",
    )


def _check_mediapipe(deep: bool) -> ComponentCheck:
    if not installed("mediapipe"):
        return ComponentCheck("mediapipe", False, "mediapipe paketi yok (make setup-pipeline)")
    mp_dir = get_settings().assets_dir / "mediapipe"
    missing = [name for name in MEDIAPIPE_FILES if not (mp_dir / name).is_file()]
    if missing:
        return ComponentCheck(
            "mediapipe", False, f"{_rel(mp_dir)}/ içinde eksik: {', '.join(missing)} (make models)"
        )
    if deep:
        from app.pipeline import landmarks, segmentation

        landmarks._get_landmarker()
        segmentation._get_mp_segmenter()
    return ComponentCheck("mediapipe", True, ", ".join(MEDIAPIPE_FILES))


def _check_ultralytics() -> ComponentCheck:
    if not installed("ultralytics"):
        return ComponentCheck("ultralytics", False, "ultralytics paketi yok (make setup-ml)")
    return ComponentCheck("ultralytics", True, "kurulu")


def _check_yolo(key: str, filename: str, deep: bool) -> ComponentCheck:
    settings = get_settings()
    if not settings.enable_classifiers:
        return ComponentCheck(key, False, "BURUN_ENABLE_CLASSIFIERS=false: YOLO kapalı")
    weights = settings.assets_dir / "weights" / filename
    if not weights.is_file():
        return ComponentCheck(key, False, f"{_rel(weights)} yok (assets/weights/README.md)")
    if not installed("ultralytics"):
        return ComponentCheck(key, False, "ultralytics paketi yok (make setup-ml)")
    if deep:
        from app.pipeline import landmarks, segmentation

        loader = landmarks._get_yolo_pose if key == "yolo_pose" else segmentation._get_yolo_seg
        if loader() is None:
            return ComponentCheck(key, False, f"{filename} yüklenemedi (ayrıntı günlükte)")
    return ComponentCheck(key, True, filename)
