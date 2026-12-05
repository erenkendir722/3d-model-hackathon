"""Docker imajı öz denetimi: paketler, model dosyaları ve FLAME önbellekleri. Yalnız sayısal çıktı verir.

Akışın her aşamasında yedek yol var. Eksik bir sistem kütüphanesi (ör. libGL) bu yüzden hata vermez,
akış sessizce yer tutucu kafaya düşer. Bu betik derlemede (Dockerfile) koşar ve böyle bir durumda derlemeyi
durdurur. FLAME varsa ısınma burada yapılır, önbellekleri imaja yazılır ve ilk iş hızlanır.

Kurulu imajda elle denetim:
    docker compose exec burun3d python /app/scripts/docker_smoke.py
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

# Akışın içe aktardığı ağır paketler (backend/app/pipeline). Biri eksikse o aşama yedek yola düşer.
REQUIRED_MODULES = (
    "numpy",
    "torch",
    "cv2",
    "mediapipe",
    "open3d",
    "scipy",
    "trimesh",
    "xatlas",
    "onnxruntime",
    "pi_heif",
)


def _check_imports(failures: list[str]) -> None:
    for name in REQUIRED_MODULES:
        t0 = time.perf_counter()
        try:
            mod = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - eksik .so dosyaları OSError/ImportError olarak gelir
            failures.append(f"içe aktarılamadı: {name}: {exc}")
            continue
        version = getattr(mod, "__version__", "?")
        print(f"  ✓ {name} {version} ({time.perf_counter() - t0:.2f} sn)")


def _check_mediapipe_models(failures: list[str]) -> None:
    """Isınma hataları yutar. Burada model dosyalarının gerçekten yüklendiği ayrıca denetlenir."""
    from app.pipeline import landmarks, segmentation

    for label, mod, attr in (
        ("FaceLandmarker", landmarks, "_get_landmarker"),
        ("ImageSegmenter", segmentation, "_get_mp_segmenter"),
    ):
        loader = getattr(mod, attr, None)
        if loader is None:  # işlev yeniden adlandırıldıysa derleme kırılmasın; ısınma yine dener
            print(f"  ! {label}: {mod.__name__}.{attr} bulunamadı, denetim atlandı")
            continue
        try:
            loader()
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{label} yüklenemedi: {exc}")
        else:
            print(f"  ✓ {label}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", action="store_true", help="derlemede: FLAME varsa önbellekleri üret")
    parser.add_argument("--require-flame", action="store_true", help="FLAME yoksa hata ver")
    args = parser.parse_args()

    failures: list[str] = []
    print("Burun 3D imaj denetimi")
    _check_imports(failures)
    if failures:  # paketler yoksa model denetimi anlamsız
        print("\n".join(f"  ✖ {f}" for f in failures))
        return 1

    from app.config import get_settings, resolve_device
    from app.pipeline.flame.model import _find_flame_pkl

    settings = get_settings()
    print(f"  cihaz: {resolve_device(settings.device)} · assets: {settings.assets_dir}")
    _check_mediapipe_models(failures)

    flame_dir = settings.assets_dir / "flame"
    pkl = _find_flame_pkl(flame_dir)
    if pkl is None:
        msg = "FLAME yok: imaj yer tutucu kafayla çalışır (docs/docker.md, 'FLAME')"
        if args.require_flame:
            failures.append(msg)
        else:
            print(f"  ! {msg}")
    else:
        print(f"  ✓ FLAME: {pkl.name} ({pkl.stat().st_size / 1e6:.1f} MB)")

    if pkl is not None or args.build:
        from app.pipeline.orchestrator import warmup

        t0 = time.perf_counter()
        warmup()
        print(f"  ısınma: {time.perf_counter() - t0:.1f} sn")
    if pkl is not None:
        for cache in (
            flame_dir / "flame_cached.npz",
            settings.assets_dir / "precomputed" / "mp_to_flame_embedding.npz",
        ):
            if cache.is_file():
                print(f"  ✓ önbellek: {cache.name} ({cache.stat().st_size / 1e6:.1f} MB)")
            else:
                failures.append(f"FLAME önbelleği üretilemedi: {cache} (yukarıdaki ısınma günlüğüne bakın)")

    if failures:
        print("\n".join(f"  ✖ {f}" for f in failures))
        return 1
    print("✅ imaj hazır")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
