#!/usr/bin/env python3
"""Benzerlik ölçümü (make eval): Set A'dan model, Set B'de sayılar. Sahip: Eren.

docs/benzerlik_plani.md §2.2, §3 ve Faz 0.5. Ölçümün kendisi backend/app/eval/ içindedir.

Kullanım:
    make eval KISI=<kisi>                         # Set A akıştan geçer, model Set B'de ölçülür
    make eval KISI=<kisi> MODEL=<iş çıktısı>      # var olan model.glb + metadata.json ölçülür
    make eval KISI=<kisi> KAYDET=1                # JSON ayrıca docs/sonuclar/'a yazılır (commit için)

    cd backend && uv run python ../scripts/eval_likeness.py <kisi> [--model KLASÖR] [--docs]

Girdi: data/capture/<kisi>/A/ (front, right45, left45, right90, left90, video) ve data/capture/<kisi>/B/
(aynı beş açı + below, above; bir açının ek kareleri <açı>_2, <açı>_3 …, sayılar karelerin ortalaması).
Set B hiçbir zaman akışa girmez.

Çıktı: data/eval/<kisi>/<tarih-saat>_<commit>/ altında olcum.json; akış çalıştıysa model/ (model.glb,
metadata.json). JSON yalnız sayı taşır: hata, oran, sayım, kamera açısı. Süreler JSON'a yazılmaz (iki çalıştırma
aynı metni versin); ekrana yazılır.

Gizlilik (CLAUDE.md §3): betik görüntü göstermez, dışarı göndermez, dosya adı ya da EXIF yazmaz. data/ git'te
yoktur; docs/sonuclar/'a yalnız JSON (sayılar) kopyalanır.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO / "backend"
if str(BACKEND_DIR) not in sys.path:  # cd backend && python ../scripts/…: sys.path[0] betiğin klasörüdür
    sys.path.insert(0, str(BACKEND_DIR))
SCHEMA = "burun3d-eval/1"

LABELS: dict[str, tuple[str, str]] = {  # anahtar → (Türkçe ad, birim)
    "profile_contour_mm": ("Profilde burun konturu hatası", "mm"),
    "profile_iou": ("±90° silüet örtüşmesi (IoU)", ""),
    "nose_width_mm": ("Burun genişliği hatası", "mm"),
    "alar_position_mm": ("Kanat konumu hatası", "mm"),
    "color_de2000_median": ("Renk farkı ΔE2000 (bölge medyanı)", ""),
    "color_de2000_rel_median": ("  göreli (görünüm pozlaması ayrık)", ""),
    "sharpness_ratio": ("Keskinlik oranı (model/foto)", ""),
    "landmark_mm": ("Yüz noktası hatası", "mm"),
    "eye_opening_iou": ("Göz açıklığı örtüşmesi (IoU)", ""),
    "nostril_iou": ("Burun deliği örtüşmesi (IoU)", ""),
    "ridge_lateral_mm": ("Burun sırtı yanal sapma", "mm"),
    "defects_total": ("Kusur (ters üçgen+delik+sivri)", ""),
}
# Profil biçimi (backend/app/eval/profile.py): model − foto, işaretli; hedefsiz, tanı
PROFILE_SHAPE_LABELS: dict[str, tuple[str, str]] = {
    "profile_chin_signed_mm": ("Çene, burun ucuna göre (+ = model önde)", "mm"),
    "profile_chin_angle_signed_deg": ("  açı N'–Prn–Pg' (+ = modelde geniş)", "°"),
    "profile_nose_root_signed_mm": ("Burun kökü (+ = model dışarıda)", "mm"),
    "profile_nose_dorsum_signed_mm": ("Burun sırtı", "mm"),
    "profile_nose_tip_signed_mm": ("Burun ucu", "mm"),
    "profile_nose_columella_signed_mm": ("Kolumella", "mm"),
}
REGION_NAMES = {
    "alin": "alın",
    "yanak": "yanak",
    "burun": "burun",
    "dudak": "dudak",
    "goz_cevresi": "göz çevresi",
    "kulak": "kulak",
    "boyun": "boyun",
}
STATUS_TEXT = {
    "ok": "ölçüldü",
    "missing": "dosya yok",
    "no_face": "yüz bulunamadı",
    "pnp_failed": "kamera kurulamadı",
    "error": "hata",
}


class UsageError(Exception):
    pass


# ---------------------------------------------------------------- sürüm


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False)
    return out.stdout.strip() if out.returncode == 0 else ""


def version_info() -> dict[str, Any]:
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    return {
        "commit": _git("rev-parse", "--short", "HEAD") or "bilinmiyor",
        "describe": _git("describe", "--tags", "--always") or "bilinmiyor",
        "dirty": dirty,  # True: ölçülen kod commit'teki kod değil
    }


# ---------------------------------------------------------------- akış (Set A)


def run_pipeline(set_a: Path, out_dir: Path) -> float:
    """Set A'yı arayüzün göndereceği biçimde (tarayıcı küçültmesi) süreç içi akıştan geçirir; model.glb ve
    metadata.json out_dir'e yazılır. Girdi kopyaları iş biter bitmez silinir. Dönen: akış süresi (sn)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import demo_timing  # aynı klasör: find_inputs ve browser_upload arayüzle aynı kuralı izler

    from app.core.jobs import JobStore
    from app.pipeline import orchestrator

    try:
        inputs = demo_timing.find_inputs(set_a)
    except demo_timing.InputError as exc:
        raise UsageError(f"Set A: {exc}") from exc
    uploads = [demo_timing.browser_upload(slot, path, True) for slot, path in inputs.photos.items()]
    orchestrator.warmup()
    tmp = Path(tempfile.mkdtemp(prefix="burun_eval_"))
    store = JobStore(tmp)
    try:
        job = store.create()
        inputs_dir = store.inputs_dir(job.job_id)
        photos: dict[str, Path] = {}
        for up in uploads:
            photos[up.slot] = inputs_dir / f"{up.slot}{up.suffix}"
            photos[up.slot].write_bytes(up.data)
        video = None
        if inputs.video is not None:
            video = inputs_dir / f"video{inputs.video.suffix.lower()}"
            shutil.copyfile(inputs.video, video)
        t0 = time.perf_counter()
        orchestrator.run_job(store, job.job_id, orchestrator.JobInputs(photos=photos, video=video))
        elapsed = time.perf_counter() - t0
        status = store.get(job.job_id)
        if status is None or status.status != "done":
            code = status.error.code if status is not None and status.error else "?"
            raise RuntimeError(f"akış tamamlanamadı ({code})")
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("model.glb", "metadata.json"):
            shutil.copyfile(store.outputs_dir(job.job_id) / name, out_dir / name)
        store.delete(job.job_id)  # girdi kopyaları kişisel veri
        return elapsed
    finally:
        store.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- rapor


def _fmt(value: Any, unit: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    text = f"{value:.3f}" if abs(value) < 10 else f"{value:.1f}"
    return f"{text} {unit}".strip()


def render_report(doc: dict[str, Any], json_path: Path, timings: dict[str, float]) -> str:
    v, m, s = doc["version"], doc["model"], doc["summary"]
    warn = ", ".join(m["warnings"]) or "yok"
    lines = [
        f"Benzerlik ölçümü: {doc['person']} · sürüm {v['describe']}"
        + (" (commit edilmemiş değişiklik var)" if v["dirty"] else ""),
        f"Model: {m['source']} · topoloji {m['topology']} · akış uyarıları: {warn}",
        f"Set B: {len(s['views_measured'])}/{len(doc['views'])} görünüm ölçüldü",
        "",
        f"  {'Ölçü':40} {'Değer':>10}  {'Hedef':>8}  Durum",
    ]
    for key, (label, unit) in LABELS.items():
        target = doc["targets"].get(key, {"target": "", "met": None})  # hedefsiz ölçü: yalnız tanı
        mark = {True: "✔", False: "✖", None: "·"}[target["met"]]
        goal = target["target"].replace("<=", "≤").replace(">=", "≥")
        lines.append(f"  {label:40} {_fmt(s.get(key), unit):>10}  {goal:>8}  {mark}")
        if key == "profile_contour_mm" and s.get("profile_contour_max_mm") is not None:
            lines.append(f"  {'  (bantta en büyük)':40} {_fmt(s['profile_contour_max_mm'], 'mm'):>10}")
        if key == "landmark_mm" and s.get("landmark_profile_mm") is not None:
            lines.append(
                f"  {'  (profil, YOLO-pose; yalnız tanı)':40} {_fmt(s['landmark_profile_mm'], 'mm'):>10}"
            )
        if key == "eye_opening_iou" and s.get("eye_opening_axis_mm") is not None:
            lines.append(
                f"  {'  merkez farkı, göz ekseni (+ = dışa)':40} {_fmt(s['eye_opening_axis_mm'], 'mm'):>10}"
            )
            lines.append(
                f"  {'  merkez farkı, dik (+ = aşağı)':40} {_fmt(s['eye_opening_perp_mm'], 'mm'):>10}"
            )
            lines.append(
                f"  {'  kontur eksik / küre taşan':40} "
                f"{_fmt(s['eye_opening_missing']):>10} {_fmt(s['eye_opening_spill']):>8}"
            )
        if key == "nostril_iou" and s.get("nostril_area_ratio") is not None:
            lines.append(f"  {'  alan oranı (model / foto)':40} {_fmt(s['nostril_area_ratio']):>10}")
            lines.append(f"  {'  merkez farkı':40} {_fmt(s['nostril_offset_mm'], 'mm'):>10}")
            lines.append(
                f"  {'  karşıtlık farkı (deri − delik, L*)':40} {_fmt(s['nostril_contrast_diff']):>10}"
            )
        if key == "landmark_mm" and s.get("eye_aperture_mm") is not None:
            lines.append(f"  {'  (göz kapağı açıklığı farkı)':40} {_fmt(s['eye_aperture_mm'], 'mm'):>10}")
            lines.append(
                f"  {'    işaretli (+ = model daha açık)':40} {_fmt(s['eye_aperture_signed_mm'], 'mm'):>10}"
            )
    shape = [k for k in PROFILE_SHAPE_LABELS if s.get(k) is not None]
    if shape:
        lines += [
            "",
            "  Profil biçimi (±90°, model − foto, kendi hizasıyla; tanı, hedefsiz; burun gözle doğrulanmadı)",
            f"  {'':40} {'ortalama':>10}  {'sağ':>7} {'sol':>7}",
        ]
        for key in shape:
            label, unit = PROFILE_SHAPE_LABELS[key]
            right = doc["views"].get("right90", {}).get(key)
            left = doc["views"].get("left90", {}).get(key)
            lines.append(f"  {label:40} {_fmt(s[key], unit):>10}  {_fmt(right):>7} {_fmt(left):>7}")
    regions = s.get("color_de2000_by_region") or {}
    if regions:
        lines += [
            "",
            "  ΔE2000 bölge bölge: " + " · ".join(f"{REGION_NAMES[k]} {v:.1f}" for k, v in regions.items()),
        ]
    regions_rel = s.get("color_de2000_rel_by_region") or {}
    if regions_rel:
        lines.append(
            "            göreli: " + " · ".join(f"{REGION_NAMES[k]} {v:.1f}" for k, v in regions_rel.items())
        )
    lines.append("")
    for slot, view in doc["views"].items():
        text = STATUS_TEXT.get(view.get("status", "error"), view.get("status"))
        if view.get("frames", 1) > 1:
            text += f", {view['frames']} kare"
        cam = view.get("camera")
        if cam:
            text += f" ({cam['method']}, {cam['pnp_points']} nokta, yaw {cam['yaw_deg']:+.0f}°, pitch {cam['pitch_deg']:+.0f}°"
            if cam.get("pnp_nose_points"):
                text += ", burun noktalı PnP"
            if cam.get("contour_rotation_deg") is not None:
                text += (
                    f", kontur hizası {cam['contour_rotation_deg']:+.1f}° ölçek {cam['contour_scale']:.3f}"
                )
            text += ")"
        lines.append(f"  {slot:8} {text}")
    d = doc["defects"]
    lines += [
        "",
        (
            f"  Kusurlar: ters üçgen {d['flipped_faces']} · delik {d['holes']} · sivri {d['spikes']}"
            f" · FLAME'e göre en büyük fark {d['flame_residual_max_mm']} mm"
            + (
                " · sivri bölgeleri: "
                + ", ".join(f"{REGION_NAMES.get(k, 'diğer')} {v}" for k, v in d["spikes_by_region"].items())
                if d.get("spikes_by_region")
                else ""
            )
        ),
        "",
        "Süre: " + " · ".join(f"{k} {v:.1f} sn" for k, v in timings.items()),
        f"JSON: {json_path.relative_to(REPO) if json_path.is_relative_to(REPO) else json_path}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- ana akış


def claim_run_dir(parent: Path, name: str) -> Path:
    """Ölçüm klasörünü atomik olarak ayırır. Ad saniye hassasiyetinde olduğundan aynı anda başlayan
    iki ölçüm aynı klasöre yazıp birbirinin olcum.json'ını ezerdi; ad doluysa -2, -3… eki alır."""
    parent.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        path = parent / (name if n == 1 else f"{name}-{n}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            n += 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set B'de benzerlik ölçümü (yalnız sayı).")
    parser.add_argument("kisi", help="data/capture/<kisi>/ klasör adı")
    parser.add_argument("--model", type=Path, help="var olan iş çıktısı (model.glb + metadata.json)")
    parser.add_argument("--docs", action="store_true", help="JSON'u docs/sonuclar/'a da yaz")
    args = parser.parse_args(argv)

    from app.eval.glb import ModelError, load_model
    from app.eval.likeness import evaluate, find_setb, rounded

    capture = REPO / "data" / "capture" / args.kisi
    set_a, set_b = capture / "A", capture / "B"
    if not find_setb(set_b):
        print(f"Set B bulunamadı ya da boş: data/capture/{args.kisi}/B/ (§3 dosya adları)", file=sys.stderr)
        return 2
    version = version_info()
    eval_root = REPO / "data" / "eval" / args.kisi
    run_name = f"{datetime.now():%Y%m%d-%H%M%S}_{version['commit']}"
    run_dir: Path | None = None  # ilk gerektiği anda ayrılır: hata yolunda boş klasör kalmaz
    timings: dict[str, float] = {}
    try:
        if args.model is not None:
            model_dir, source = args.model.resolve(), "var olan iş çıktısı"
        else:
            if not set_a.is_dir():
                print(f"Set A bulunamadı: data/capture/{args.kisi}/A/", file=sys.stderr)
                return 2
            run_dir = claim_run_dir(eval_root, run_name)
            model_dir, source = run_dir / "model", "akış (Set A)"
            print("Set A akıştan geçiyor…", flush=True)
            timings["akış"] = run_pipeline(set_a, model_dir)
        model = load_model(model_dir)
    except UsageError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (ModelError, RuntimeError) as exc:
        print(f"Model ölçülemiyor: {exc}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    result = evaluate(model, set_b, progress=lambda step: print(f"  ölçülüyor: {step}", flush=True))
    timings["ölçüm"] = time.perf_counter() - t0
    meta = model.metadata
    doc = rounded(
        {
            "schema": SCHEMA,
            "person": args.kisi,
            "version": version,
            "model": {
                "source": source,
                "topology": meta.get("topology"),
                "warnings": model.warning_codes,
                "inputs_used": meta.get("inputs_used", {}),
            },
            **result,
        }
    )
    if run_dir is None:
        run_dir = claim_run_dir(eval_root, run_name)
    json_path = run_dir / "olcum.json"
    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    json_path.write_text(text, encoding="utf-8")
    if args.docs:
        docs_path = (
            REPO / "docs" / "sonuclar" / f"{datetime.now():%Y-%m-%d}_{version['describe']}_{args.kisi}.json"
        )
        docs_path.write_text(text, encoding="utf-8")
        print(f"Kayıt: {docs_path.relative_to(REPO)}")
    print(render_report(doc, json_path, timings))
    return 0


if __name__ == "__main__":
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    sys.exit(main())
