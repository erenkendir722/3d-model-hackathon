"""Uçtan uca süre ve profil burun kontur hatası (mm) ölçüm betiği. Sahip: Ayhan.

Kullanım:
    cd backend && uv run python ../scripts/benchmark_pipeline.py --max-subjects 5
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.pipeline import landmarks, quality, segmentation
from app.pipeline.fitting import fit_multiview, refine_nose
from app.pipeline.io import extract_video_frames, load_image

SLOTS = ("front", "right45", "left45", "right90", "left90")


def benchmark_subject(subj_dir: Path) -> dict[str, object] | None:
    photos = {s: subj_dir / f"{s}.jpg" for s in SLOTS if (subj_dir / f"{s}.jpg").is_file()}
    if not {"front", "right45", "left45"}.issubset(photos.keys()):
        return None

    t0 = time.perf_counter()
    loaded = {s: load_image(p) for s, p in photos.items()}
    vid_path = subj_dir / "video.mp4"
    vid_frames = extract_video_frames(vid_path) if vid_path.is_file() else []
    t_io = time.perf_counter() - t0

    t1 = time.perf_counter()
    obs = {s: landmarks.detect_with_fallback(im.rgb, s) for s, im in loaded.items()}
    masks = {s: segmentation.segment(im.rgb) for s, im in loaded.items()}
    issues = {s: [it.code for it in quality.check(loaded[s].rgb, s, obs[s], masks[s])] for s in loaded}  # type: ignore[arg-type]
    t_lm = time.perf_counter() - t1

    t2 = time.perf_counter()
    fit = fit_multiview(loaded, observations=obs, video_frames=vid_frames)
    t_fit = time.perf_counter() - t2

    t3 = time.perf_counter()
    ref = refine_nose(fit, loaded, observations=obs, masks_by_slot=masks)
    t_ref = time.perf_counter() - t3

    total_s = time.perf_counter() - t0
    return {
        "subject": subj_dir.name,
        "views": list(photos.keys()),
        "video_frames_extracted": len(vid_frames),
        "video_views_used": fit.video_views_used,
        "reproj_error_px": round(fit.reproj_error_px, 2),
        "contour_err_before_mm": round(ref.contour_error_before_mm, 2) if ref.contour_error_before_mm is not None else None,
        "contour_err_after_mm": round(ref.contour_error_after_mm, 2) if ref.contour_error_after_mm is not None else None,
        "timings_s": {
            "io": round(t_io, 2),
            "landmarks_seg_quality": round(t_lm, 2),
            "fitting": round(t_fit, 2),
            "nose_refine": round(t_ref, 2),
            "total_ml_3d": round(total_s, 2),
        },
        "issues": issues,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "dev")
    parser.add_argument("--max-subjects", type=int, default=5)
    args = parser.parse_args()

    # Isınma (süre ölçümüne dahil değil: docs/architecture.md)
    landmarks.warmup()

    subj_dirs = [d for d in sorted(args.data_dir.iterdir()) if d.is_dir()][: args.max_subjects]
    results = []
    for sdir in subj_dirs:
        res = benchmark_subject(sdir)
        if res is not None:
            results.append(res)
            t = res["timings_s"]
            print(
                f"[{res['subject']}] süre={t['total_ml_3d']}s "  # type: ignore[index]
                f"(fit={t['fitting']}s, refine={t['nose_refine']}s) | "  # type: ignore[index]
                f"reproj={res['reproj_error_px']}px | "
                f"profil_hata: {res['contour_err_before_mm']} -> {res['contour_err_after_mm']} mm",
                flush=True,
            )

    if results:
        totals = [float(r["timings_s"]["total_ml_3d"]) for r in results]  # type: ignore[index]
        befores = [float(r["contour_err_before_mm"]) for r in results if r["contour_err_before_mm"] is not None]
        afters = [float(r["contour_err_after_mm"]) for r in results if r["contour_err_after_mm"] is not None]
        print("\n=== BENCHMARK ÖZETİ ===")
        print(f"Kişi sayısı          : {len(results)}")
        print(f"Ort. ML+3D Süresi    : {np.mean(totals):.2f} sn (hedef bütçe: ≤13 sn, toplam sistem ≤30 sn)")
        if befores and afters:
            print(f"Profil Kontur Hatası : {np.mean(befores):.2f} mm -> {np.mean(afters):.2f} mm")

        out_json = REPO_ROOT / "data" / "runtime" / "benchmark_summary.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
