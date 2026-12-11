#!/usr/bin/env python3
"""Kurulum denetimi (make doctor): bileşenler, cihaz, ayarlar, git kancaları. Sahip: Eren.

Yüz verisine dokunmaz; yalnız dosya adı, sürüm ve ayar yazar.

Kullanım:
    make doctor                 # derin: FLAME, MediaPipe ve YOLO modelleri gerçekten yüklenir (birkaç saniye)
    make doctor HAFIF=1         # yalnız dosya, ayar ve paket denetimi (/api/health ile aynı)
    cd backend && uv run python ../scripts/doctor.py [--hafif]

Hackathonda FLAME ve YOLO-pose eksikken akış sessizce yer tutucu kafayla ya da profilsiz çıkıyordu
(docs/benzerlik_plani.md Faz 0.4). Ölçümden ya da demodan önce bu denetim yeşil olmalı.

Çıkış kodu: 0 = eksik yok (sarı notlar olabilir); 1 = en az bir kırmızı satır.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# app/core/components.py COMPONENT_KEYS
LABELS = {
    "pipeline": "3D akış paketleri",
    "flame": "FLAME 2023",
    "mediapipe": "MediaPipe",
    "ultralytics": "ultralytics",
    "yolo_pose": "YOLO-pose",
    "yolo_seg": "YOLO-seg",
}
# Eksikse akış neye düşer (orchestrator.py yedek zinciri)
IMPACT = {
    "pipeline": "3D akış çalışmaz, yer tutucu kafa çıkar",
    "flame": "yer tutucu kafa çıkar, model kişiye benzemez",
    "mediapipe": "yüz noktası bulunamaz, yer tutucu kafa ya da ortalama yüz çıkar",
    "ultralytics": "YOLO-pose ve YOLO-seg çalışmaz",
    "yolo_pose": "gerçek ±90° profilde yüz noktası çıkmaz, profil dokudan ve bindirmeden düşer",
    "yolo_seg": "burun kanadı genişliği hedefi ve gözlük/burun kontrolleri atlanır",
}
# Varsayılandan sapınca sarı not düşülen kalite ayarları (app/config.py)
QUALITY_SETTINGS = (
    "enable_nose_refine",  # varsayılan kapalı (docs/benzerlik_plani.md, 1.3)
    "enable_eyelid_fit",  # varsayılan açık (docs/benzerlik_plani.md, 1.1)
    "texture_size",
    "texture_multiband",
    "texture_video_tone",
    "texture_equalize",
    "video_max_frames",
    "video_deadline_s",
    "mock_stage_delay_s",
)

NOISE_TAIL = 25  # bir bileşen eksikse gösterilen günlük satırı

OK, NOTE, FAIL = "ok", "note", "fail"
MARK = {OK: "✔", NOTE: "!", FAIL: "✖"}
COLOR = {OK: "\033[32m", NOTE: "\033[33m", FAIL: "\033[31m"}


@dataclass(frozen=True)
class Row:
    level: str
    label: str
    detail: str


@contextlib.contextmanager
def captured_stderr() -> Iterator[list[str]]:
    """Süreç düzeyinde stderr'i (fd 2) yakalar: MediaPipe/LiteRT'nin C++ günlükleri çıktıyı boğmasın.
    Satırlar bloğun sonunda listeye yazılır; çağıran yalnız bir denetim başarısızsa gösterir."""
    lines: list[str] = []
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            yield lines
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            tmp.seek(0)
            lines.extend(tmp.read().decode("utf-8", "replace").splitlines())


def component_rows(deep: bool) -> tuple[list[Row], list[str]]:
    """Bileşen satırları ve denetim sırasında stderr'e yazılanlar."""
    from app.core.components import check_components

    with captured_stderr() as noise:
        checks = check_components(deep=deep)
    rows = [
        Row(OK, LABELS[c.key], c.detail)
        if c.ok
        else Row(FAIL, LABELS[c.key], f"{c.detail}. Sonuç: {IMPACT[c.key]}")
        for c in checks
    ]
    return rows, noise


def device_row() -> Row:
    from app.config import get_settings, resolve_device

    try:
        import torch
    except ImportError:
        return Row(FAIL, "Cihaz", "torch yok (make setup-pipeline)")
    device = resolve_device(get_settings().device)
    detail = f"{device} (torch {torch.__version__})"
    if device == "cuda":
        if not torch.cuda.is_available():
            return Row(FAIL, "Cihaz", f"{detail}: BURUN_DEVICE=cuda ama CUDA kullanılamıyor")
        detail += f", {torch.cuda.get_device_name(0)}"
    if shutil.which("nvidia-smi") and device != "cuda":
        return Row(
            FAIL,
            "Cihaz",
            f"{detail}: NVIDIA GPU var ama torch CUDA'yı görmüyor (CUDA'lı torch ya da sürücü sürümü; "
            "docs/benzerlik_plani.md §9)",
        )
    return Row(OK, "Cihaz", detail)


def settings_rows() -> list[Row]:
    """Varsayılandan sapan ayarlar sarı (oturtma ve YOLO anahtarları bileşen satırlarında)."""
    from app.config import Settings, get_settings

    settings = get_settings()
    rows: list[Row] = []
    for name in QUALITY_SETTINGS:
        value, default = getattr(settings, name), Settings.model_fields[name].default
        if value != default:
            rows.append(Row(NOTE, "Ayar", f"BURUN_{name.upper()}={value} (varsayılan {default})"))
    return rows or [Row(OK, "Ayarlar", "varsayılanlar")]


def hooks_row() -> Row:
    try:
        out = subprocess.run(
            ["git", "config", "core.hooksPath"],
            check=False,  # ayar yoksa git 1 döner: "etkin değil" satırı
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return Row(NOTE, "Git kancaları", "git çalıştırılamadı")
    if out.stdout.strip() == "scripts/hooks":
        return Row(OK, "Git kancaları", "scripts/hooks (kişisel veri koruması)")
    return Row(FAIL, "Git kancaları", "etkin değil: make hooks (yoksa yüz verisi commit'e girebilir)")


def scan_row(deep: bool) -> Row:
    """Faz 2 taraması (isteğe bağlı): Docker, sabit COLMAP imajı ve derin denetimde kapsayıcıda GPU.
    Eksikse sarı not: akış Yol 1'de (fotoğraflardan oturtma) kalır."""
    try:
        from app.pipeline.scan.colmap import colmap_status

        status = colmap_status(gpu=deep)
    except (ImportError, OSError, ValueError) as exc:  # denetim çökmesin
        return Row(NOTE, "Tarama (Faz 2)", f"denetlenemedi: {exc}")
    if status.ok:
        return Row(OK, "Tarama (Faz 2)", f"COLMAP {status.detail}")
    return Row(NOTE, "Tarama (Faz 2)", f"{status.detail}. Sonuç: tarama yapılmaz, akış Yol 1'de kalır")


def render(rows: list[Row], color: bool) -> str:
    width = max(len(r.label) for r in rows)
    lines = []
    for r in rows:
        line = f"  {MARK[r.level]} {r.label.ljust(width)}  {r.detail}"
        lines.append(f"{COLOR[r.level]}{line}\033[0m" if color else line)
    fails = sum(r.level == FAIL for r in rows)
    notes = sum(r.level == NOTE for r in rows)
    summary = f"{fails} eksik" if fails else "hazır"
    if notes:
        summary += f", {notes} not"
    lines.append(f"Sonuç: {summary}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Burun 3D kurulum denetimi (yalnız yerel; yüz verisine dokunmaz)"
    )
    parser.add_argument("--hafif", action="store_true", help="modelleri yükleme; yalnız dosya, ayar ve paket")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")

    component, noise = component_rows(deep=not args.hafif)
    rows = [*component, device_row(), scan_row(deep=not args.hafif), *settings_rows(), hooks_row()]
    kind = "hafif" if args.hafif else "derin"
    print(
        f"Burun 3D kurulum denetimi ({kind}): {platform.system()} {platform.machine()}, "
        f"Python {platform.python_version()}"
    )
    print(render(rows, color=sys.stdout.isatty() and "NO_COLOR" not in os.environ))
    failed = any(r.level == FAIL for r in component)
    if failed and noise:
        print(f"Bileşen denetiminin günlüğü (son {min(len(noise), NOISE_TAIL)} satır):")
        print("\n".join(f"    {line}" for line in noise[-NOISE_TAIL:]))
    return 1 if any(r.level == FAIL for r in rows) else 0


if __name__ == "__main__":
    # Windows'ta Git Bash ya da yönlendirilmiş çıktı cp1254'tür; ✔ ve ✖ yazarken çöker.
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8")
    sys.exit(main())
