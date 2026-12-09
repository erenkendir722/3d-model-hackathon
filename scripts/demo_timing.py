#!/usr/bin/env python3
"""Demo makinesi süre ölçümü: yalnız sayısal çıktı. Sahip: Eren.

Kullanım (Windows'ta da aynı; make gerekmez):
    cd backend
    uv run python ../scripts/demo_timing.py <girdi_klasörü>                    # süreç içi, 3 tur
    uv run python ../scripts/demo_timing.py <girdi_klasörü> --runs 5 --json ../olcum.json
    uv run python ../scripts/demo_timing.py <girdi_klasörü> --server http://127.0.0.1:8000

Girdi klasörü (dev seti düzeni, data/dev/<kisi>/):
    front.*, right45.*, left45.*   zorunlu (jpg, jpeg, png, webp, heic, heif)
    right90.*, left90.*            isteğe bağlı
    video.mp4 | video.mov | .m4v   isteğe bağlı

Kipler:
- Süreç içi (varsayılan): sunucu açılışındaki ısınma ayrı ölçülür. Sonra orkestratör her turda
  doğrudan çağrılır ve aşama süreleri okunur.
- --server: arayüzün yaptığını taklit eder. Yükleme yapılır, iş 4 Hz yoklanır, sonra GLB ve
  metadata indirilir. Süre "Oluştur"a basıldığı andan modelin indiği ana kadardır (F18).
  Sunucu ayrıca `make demo` ile açılmış olmalı.
- İki kipte de fotoğraflar tarayıcıdaki gibi önceden küçültülür (frontend/src/features/upload/
  downscale.ts: uzun kenar 4096, JPEG 0,92; HEIC olduğu gibi gider). Kapatmak için --no-downscale.

Gizlilik (CLAUDE.md §3):
- Betik hiçbir görüntüyü göstermez ve dışarı göndermez. --server yalnız yerel adres kabul eder.
- Klasör yolu ve dosya adları çıktıya yazılmaz; yalnız alan adları yazılır.
- Her turun girdileri ve çıktıları tur biter bitmez silinir (sunucuda DELETE /api/jobs/{id}).

Süre bütçesi yok (6 Aralık 02:00 kararı); ölçüm yalnız bilgi içindir. Tek kesin sınır yarışmanın 10 dk kuralıdır.

Çıkış kodu: 0 = tüm turlar bitti ve en kötü süre ≤ 10 dk; 1 = bir tur başarısız ya da sınır aşıldı;
2 = girdi ya da bağlantı hatası.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

LIMIT_S = 600.0  # yarışma kuralı: model 10 dk içinde çıkmalı (Kişi 1 çıkmazsa sıfır puan)
REQUIRED = ("front", "right45", "left45")
OPTIONAL = ("right90", "left90")
STAGES = ("io", "landmarks", "fitting", "nose_refine", "texture", "export")
# İlk tasarımın aşama bütçesi; artık sınır değil, yalnız karşılaştırma için (PLAN.md "Süre").
# export satırı: GLB yazma + indirme + ilk kare.
BUDGET_S = {"io": 2.0, "landmarks": 3.0, "fitting": 6.0, "nose_refine": 4.0, "texture": 6.0, "export": 3.0}
BROWSER_MAX_SIDE = 4096  # frontend downscale.ts → MAX_UPLOAD_SIDE
BROWSER_JPEG_QUALITY = 92
BROWSER_DECODABLE = {".jpg", ".jpeg", ".png", ".webp"}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
POLL_S = 0.25
PACKAGES = (
    "torch",
    "mediapipe",
    "opencv-contrib-python",
    "open3d",
    "xatlas",
    "onnxruntime",
    "ultralytics",
    "numpy",
    "pi-heif",
)


class InputError(Exception):
    """Girdi ya da bağlantı hatası (çıkış kodu 2)."""


@dataclass
class Inputs:
    photos: dict[str, Path]
    video: Path | None


@dataclass
class Upload:
    slot: str
    data: bytes  # sunucuya giden baytlar
    suffix: str
    width: int | None  # gönderilen boyut
    height: int | None
    orig_mb: float = 0.0
    orig_width: int | None = None
    orig_height: int | None = None


@dataclass
class RunResult:
    status: str
    total_s: float
    timings: dict[str, float] = field(default_factory=dict)
    error_code: str | None = None
    warnings: list[str] = field(default_factory=list)
    topology: str | None = None
    vertex_count: int | None = None
    glb_mb: float | None = None
    video_frames: int | None = None
    upload_s: float | None = None  # yalnız --server
    server_s: float | None = None  # yalnız --server: işin sunucudaki süresi
    download_s: float | None = None  # yalnız --server: GLB + metadata indirme


# ---------------------------------------------------------------- girdiler


def find_inputs(folder: Path) -> Inputs:
    from app.pipeline.io import IMAGE_SUFFIXES, VIDEO_SUFFIXES

    if not folder.is_dir():
        raise InputError("Girdi klasörü bulunamadı.")
    photos: dict[str, Path] = {}
    video: Path | None = None
    for path in sorted(folder.iterdir()):
        stem, suffix = path.stem.lower(), path.suffix.lower()
        if stem in REQUIRED + OPTIONAL and suffix in IMAGE_SUFFIXES and stem not in photos:
            photos[stem] = path
        elif stem == "video" and suffix in VIDEO_SUFFIXES and video is None:
            video = path
    missing = [slot for slot in REQUIRED if slot not in photos]
    if missing:
        raise InputError(f"Zorunlu fotoğraf eksik: {', '.join(missing)} (beklenen ad: <alan>.jpg vb.)")
    return Inputs(photos=photos, video=video)


def _register_heif() -> None:
    try:
        from pi_heif import register_heif_opener

        register_heif_opener()
    except ImportError:
        pass


def browser_upload(slot: str, path: Path, downscale: bool) -> Upload:
    """Arayüzün sunucuya gönderdiği baytlar (downscale.ts ile aynı kural)."""
    from PIL import Image, ImageOps

    raw = path.read_bytes()
    suffix = path.suffix.lower()
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            width, height = probe.size
    except (OSError, ValueError):  # okunamıyor: olduğu gibi gönderilir, sunucu karar verir
        width = height = None
    as_is = Upload(slot, raw, suffix, width, height, round(len(raw) / 1e6, 2), width, height)
    if not downscale or suffix not in BROWSER_DECODABLE or width is None:
        return as_is
    with Image.open(io.BytesIO(raw)) as img:
        exif = img.getexif()
        upright = ImageOps.exif_transpose(img)
        w, h = upright.size
        if max(w, h) <= BROWSER_MAX_SIDE:  # tarayıcı küçük dosyayı olduğu gibi gönderir
            return as_is
        scale = BROWSER_MAX_SIDE / max(w, h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        small = upright.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        if suffix in {".jpg", ".jpeg"} and exif:
            exif[0x0112] = 1  # yön uygulandı; odak uzaklığı vb. korunur
            small.save(buf, format="JPEG", quality=BROWSER_JPEG_QUALITY, exif=exif.tobytes())
        else:
            small.save(buf, format="JPEG", quality=BROWSER_JPEG_QUALITY)
        return Upload(slot, buf.getvalue(), ".jpg", size[0], size[1], as_is.orig_mb, width, height)


def describe_video(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"suffix": path.suffix.lower(), "mb": round(path.stat().st_size / 1e6, 2)}
    try:
        import cv2
    except ImportError:  # temel kurulum: yalnız boyut
        return info
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        info.update(
            fps=round(fps, 1),
            seconds=round(frames / fps, 1) if fps else None,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()
    return info


# ---------------------------------------------------------------- ortam


def _ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (AttributeError, ValueError, OSError):
        pass
    if sys.platform == "win32":
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong)
                for name in ("total", "avail", "pagef", "availpagef", "virt", "availvirt", "ext")
            ]

        stat = _MemStatus()
        stat.dwLength = ctypes.sizeof(_MemStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return round(stat.total / 2**30, 1)
    return None


def _version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "yok"


def local_environment() -> dict[str, Any]:
    from app.config import get_settings, resolve_device

    settings = get_settings()
    env: dict[str, Any] = {
        "os": platform.platform(terse=True),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "python": platform.python_version(),
        "device": resolve_device(settings.device),
        "texture_size": settings.texture_size,
        "packages": {dist: _version(dist) for dist in PACKAGES},
    }
    try:
        import torch

        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except (ImportError, RuntimeError):  # torch yok ya da CUDA sürücüsü bozuk: cihaz satırı yeter
        pass
    return env


# ---------------------------------------------------------------- süreç içi kip


def run_inprocess(inputs: Inputs, uploads: list[Upload], runs: int) -> tuple[float, list[RunResult]]:
    from app.core.jobs import JobStore
    from app.pipeline import orchestrator

    t0 = time.perf_counter()
    orchestrator.warmup()
    warmup_s = time.perf_counter() - t0

    results: list[RunResult] = []
    tmp = Path(tempfile.mkdtemp(prefix="burun_timing_"))
    store = JobStore(tmp)
    try:
        for _ in range(runs):
            job = store.create()
            # sunucu gibi: arayüzün gönderdiği baytlar iş klasörüne yazılır, akış oradan okur
            inputs_dir = store.inputs_dir(job.job_id)
            photos: dict[str, Path] = {}
            for up in uploads:
                photos[up.slot] = inputs_dir / f"{up.slot}{up.suffix}"
                photos[up.slot].write_bytes(up.data)
            video = None
            if inputs.video is not None:
                video = inputs_dir / f"video{inputs.video.suffix.lower()}"
                shutil.copyfile(inputs.video, video)

            orchestrator.run_job(store, job.job_id, orchestrator.JobInputs(photos=photos, video=video))
            status = store.get(job.job_id)
            assert status is not None
            out = store.outputs_dir(job.job_id)
            result = RunResult(
                status=status.status,
                total_s=status.elapsed_s,
                timings={k: v for k, v in status.timings.items() if k != "total"},
                error_code=status.error.code if status.error else None,
                warnings=[w.code for w in status.warnings],
            )
            _read_outputs(result, out / "metadata.json", out / "model.glb")
            results.append(result)
            store.delete(job.job_id)  # kişisel veri: tur biter bitmez silinir
    finally:
        store.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)
    return warmup_s, results


def _read_outputs(result: RunResult, metadata_path: Path, glb_path: Path) -> None:
    if metadata_path.exists():
        _apply_metadata(result, json.loads(metadata_path.read_text(encoding="utf-8")))
    if glb_path.exists():
        result.glb_mb = round(glb_path.stat().st_size / 1e6, 2)


def _apply_metadata(result: RunResult, meta: dict[str, Any]) -> None:
    result.topology = meta.get("topology")
    vertex_map = meta.get("vertex_map") or []
    result.vertex_count = len(vertex_map) or None
    result.video_frames = (meta.get("inputs_used") or {}).get("video_frames")


# ---------------------------------------------------------------- sunucu kipi


def _check_local(base_url: str) -> str:
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in LOCAL_HOSTS:
        raise InputError(
            "--server yalnız yerel adres kabul eder (localhost / 127.0.0.1): yüz verisi dışarı çıkmaz."
        )
    return base_url.rstrip("/")


def _request(
    method: str,
    url: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _multipart(files: dict[str, tuple[str, bytes]]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    chunks: list[bytes] = []
    for name, (filename, data) in files.items():
        head = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        )
        chunks += [head.encode(), data, b"\r\n"]
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def server_environment(base: str) -> dict[str, Any]:
    try:
        code, body = _request("GET", f"{base}/api/health", timeout=5)
    except (urllib.error.URLError, OSError) as exc:
        raise InputError(f"Sunucuya bağlanılamadı ({type(exc).__name__}). Önce: make demo") from None
    if code != 200:
        raise InputError(f"/api/health {code} döndü.")
    health = json.loads(body)
    return {"server_device": health.get("device"), "server_version": health.get("version")}


def run_server(
    base: str, inputs: Inputs, uploads: list[Upload], runs: int, timeout_s: float
) -> list[RunResult]:
    files = {up.slot: (f"{up.slot}{up.suffix}", up.data) for up in uploads}
    if inputs.video is not None:  # tarayıcı videoyu olduğu gibi gönderir
        files["video"] = (f"video{inputs.video.suffix.lower()}", inputs.video.read_bytes())
    body, content_type = _multipart(files)

    results: list[RunResult] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        try:
            results.append(_server_round(base, body, content_type, t0, timeout_s))
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:  # bağlantı koptu / bozuk yanıt
            results.append(
                RunResult(
                    status="conn_error",
                    total_s=round(time.perf_counter() - t0, 3),
                    error_code=type(exc).__name__,
                )
            )
    return results


def _server_round(base: str, body: bytes, content_type: str, t0: float, timeout_s: float) -> RunResult:
    """Bir tur: "Oluştur" (t0) → yükleme → yoklama → GLB + metadata indirme. İş her durumda silinir."""
    code, resp = _request("POST", f"{base}/api/reconstruct", body, {"Content-Type": content_type})
    upload_s = round(time.perf_counter() - t0, 3)
    if code != 200:
        issues = json.loads(resp).get("issues", []) if resp else []
        return RunResult(
            status="rejected", total_s=upload_s, error_code=issues[0]["code"] if issues else f"HTTP_{code}"
        )
    job_id = json.loads(resp)["job_id"]
    try:
        job = _poll(base, job_id, t0 + timeout_s)
        result = RunResult(
            status=job.get("status", "timeout"),
            total_s=0.0,
            timings={k: v for k, v in (job.get("timings") or {}).items() if k != "total"},
            error_code=(job.get("error") or {}).get("code"),
            warnings=[w["code"] for w in job.get("warnings") or []],
            upload_s=upload_s,
            server_s=job.get("elapsed_s"),
        )
        if result.status == "done":
            t_dl = time.perf_counter()
            _, glb = _request("GET", f"{base}/api/jobs/{job_id}/model.glb")
            _, meta = _request("GET", f"{base}/api/jobs/{job_id}/metadata.json")
            result.download_s = round(time.perf_counter() - t_dl, 3)
            result.glb_mb = round(len(glb) / 1e6, 2)
            _apply_metadata(result, json.loads(meta))
        result.total_s = round(time.perf_counter() - t0, 3)
        return result
    finally:
        try:  # kişisel veri: tur biter bitmez sunucudan silinir
            _request("DELETE", f"{base}/api/jobs/{job_id}", timeout=10)
        except (urllib.error.URLError, OSError):
            print(
                f"UYARI: iş {job_id} sunucudan silinemedi; elle silin (DELETE /api/jobs/{job_id}).",
                file=sys.stderr,
            )


def _poll(base: str, job_id: str, deadline: float) -> dict[str, Any]:
    while time.perf_counter() < deadline:
        code, resp = _request("GET", f"{base}/api/jobs/{job_id}", timeout=10)
        if code == 200:
            job = json.loads(resp)
            if job["status"] in {"done", "error"}:
                return job
        time.sleep(POLL_S)
    return {"status": "timeout"}


# ---------------------------------------------------------------- rapor


def _n(x: float | None, digits: int = 2) -> str:
    return "–" if x is None else f"{x:.{digits}f}".replace(".", ",")


def summarize(results: list[RunResult]) -> dict[str, Any]:
    done = [r for r in results if r.status == "done"]
    totals = [r.total_s for r in done]
    stages: dict[str, dict[str, float]] = {}
    for stage in STAGES:
        values = [r.timings[stage] for r in done if stage in r.timings]
        if values:
            stages[stage] = {"median": statistics.median(values), "max": max(values)}
    worst = max(totals) if totals else None
    return {
        "runs": len(results),
        "done": len(done),
        "total_median_s": statistics.median(totals) if totals else None,
        "total_max_s": worst,
        "stages": stages,
        "within_limit": worst is not None and worst <= LIMIT_S and len(done) == len(results),
    }


def print_report(
    env: dict[str, Any],
    inputs_info: dict[str, Any],
    warmup_s: float | None,
    results: list[RunResult],
    summary: dict[str, Any],
    mode: str,
) -> None:
    p = print
    p("\n== Ortam ==")
    p(f"  kip          : {mode}")
    p(
        f"  sistem       : {env['os']} ({env['machine']}), {env['cpu_count']} çekirdek, RAM {_n(env['ram_gb'], 1)} GB"
    )
    p(f"  python       : {env['python']}")
    p(
        f"  cihaz        : {env.get('server_device') or env['device']}"
        + (f" · {env['gpu']}" if env.get("gpu") else "")
    )
    p(
        f"  doku boyutu  : {env['texture_size']}"
        + (" (sunucunun ayarı farklı olabilir)" if mode == "server" else "")
    )
    p("  paketler     : " + " · ".join(f"{k} {v}" for k, v in env["packages"].items()))

    p("\n== Girdiler (yalnız alan adları) ==")
    for slot, info in inputs_info.items():
        if slot == "video":
            p(
                f"  video    {info['suffix']:<6}{_n(info['mb'], 1):>7} MB  {_n(info.get('seconds'), 1)} sn  "
                f"{_n(info.get('fps'), 0)} fps  {info.get('width')}×{info.get('height')}"
            )
        else:
            p(
                f"  {slot:<8} {info['suffix']:<6}{_n(info['mb'], 1):>7} MB  {info['width']}×{info['height']}"
                f"  → gönderilen {_n(info['sent_mb'], 2)} MB {info['sent_width']}×{info['sent_height']}"
            )

    if warmup_s is not None:
        p(f"\n== Isınma (sunucu açılışı, ölçüme dahil değil) ==\n  {_n(warmup_s)} sn")

    p(f"\n== Turlar ({len(results)}) ==")
    header = f"  {'tur':<4}{'durum':<10}{'toplam':>8}" + "".join(f"{s:>12}" for s in STAGES)
    if mode == "server":
        header += f"{'yükleme':>10}{'sunucu':>9}{'indirme':>9}"
    p(header)
    for i, r in enumerate(results, 1):
        row = f"  {i:<4}{r.status:<10}{_n(r.total_s):>8}" + "".join(
            f"{_n(r.timings.get(s)):>12}" for s in STAGES
        )
        if mode == "server":
            row += f"{_n(r.upload_s):>10}{_n(r.server_s):>9}{_n(r.download_s):>9}"
        p(row)
        if r.error_code:
            p(f"       hata: {r.error_code}")

    p("\n== Özet: medyan / en kötü / ilk bütçe (sn) ==")
    for stage, stats in summary["stages"].items():
        flag = "  (ilk bütçe üstü)" if stats["max"] > BUDGET_S[stage] else ""
        p(f"  {stage:<12}{_n(stats['median']):>8}{_n(stats['max']):>8}{_n(BUDGET_S[stage], 0):>6}{flag}")
    worst = summary["total_max_s"]
    if worst is None:
        verdict = "✖ hiçbir tur bitmedi"
    elif not summary["within_limit"]:
        verdict = "✖ 10 dk sınırı aşıldı ya da bir tur başarısız"
    else:
        verdict = "✓ 10 dk sınırının altında"
    p(f"  {'TOPLAM':<12}{_n(summary['total_median_s']):>8}{_n(worst):>8}{'600':>6}  {verdict}")

    last = next((r for r in reversed(results) if r.status == "done"), None)
    if last is not None:
        p(
            f"\n  topoloji {last.topology} · GLB vertex {last.vertex_count} · GLB {_n(last.glb_mb)} MB"
            f" · video karesi {last.video_frames} · uyarılar: {', '.join(last.warnings) or 'yok'}"
        )


# ---------------------------------------------------------------- giriş


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Demo makinesi süre ölçümü (yalnız sayısal çıktı).")
    parser.add_argument("folder", type=Path, help="front/right45/left45[/right90/left90/video] içeren klasör")
    parser.add_argument("--runs", type=int, default=3, help="tur sayısı (varsayılan 3)")
    parser.add_argument("--server", metavar="URL", help="çalışan yerel sunucu, örn. http://127.0.0.1:8000")
    parser.add_argument("--texture-size", type=int, help="süreç içi kipte BURUN_TEXTURE_SIZE (örn. 1024)")
    parser.add_argument("--no-downscale", action="store_true", help="fotoğrafları tarayıcı gibi küçültme")
    parser.add_argument(
        "--timeout", type=float, default=660.0, help="--server: tur başına üst sınır (sn, 10 dk + pay)"
    )
    parser.add_argument("--json", type=Path, help="özeti bu dosyaya yaz (yalnız sayılar ve kodlar)")
    args = parser.parse_args(argv)

    if args.texture_size:
        os.environ["BURUN_TEXTURE_SIZE"] = str(args.texture_size)
    try:
        inputs = find_inputs(args.folder)
        base = _check_local(args.server) if args.server else None
        _register_heif()
        uploads = [browser_upload(slot, path, not args.no_downscale) for slot, path in inputs.photos.items()]
        inputs_info: dict[str, Any] = {
            up.slot: {
                "suffix": inputs.photos[up.slot].suffix.lower(),
                "mb": up.orig_mb,
                "width": up.orig_width,
                "height": up.orig_height,
                "sent_mb": round(len(up.data) / 1e6, 3),
                "sent_width": up.width,
                "sent_height": up.height,
            }
            for up in uploads
        }
        if inputs.video is not None:
            inputs_info["video"] = describe_video(inputs.video)

        env = local_environment()
        if base is not None:
            env.update(server_environment(base))
            warmup_s = None
            results = run_server(base, inputs, uploads, args.runs, args.timeout)
        else:
            warmup_s, results = run_inprocess(inputs, uploads, args.runs)
    except InputError as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 2

    mode = "server" if base is not None else "süreç içi"
    summary = summarize(results)
    print_report(env, inputs_info, warmup_s, results, summary, mode)
    if args.json:
        payload = {
            "mode": mode,
            "env": env,
            "inputs": inputs_info,
            "warmup_s": warmup_s,
            "runs": [asdict(r) for r in results],
            "summary": summary,
        }
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if summary["within_limit"] else 1


if __name__ == "__main__":
    # Windows'ta Git Bash ya da yönlendirilmiş çıktı cp1254'tür; ✓ ve → yazarken çöker.
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8")
    sys.exit(main())
