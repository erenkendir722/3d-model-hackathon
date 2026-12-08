#!/usr/bin/env python3
"""demo_timing.py --json çıktılarını rapor tablolarına çevirir (docs/report/REPORT.md §5.1 ve §5.2). Sahip: Eren.

Kullanım (sıra = Kişi 1, 2, 3):
    cd backend
    uv run python ../scripts/timing_to_report.py ../olcum_k1.json ../olcum_k2.json ../olcum_k3.json

Çıktı yalnız sayı ve kod içerir; demo_timing JSON'u zaten dosya adı ya da görüntü taşımaz (CLAUDE.md §3).
Markdown satırları rapora olduğu gibi yapıştırılır. Gözlem sütununa görsel yorumu Eren ekler.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

STAGES = ("io", "landmarks", "fitting", "nose_refine", "texture", "export")
LIMIT_S = 600.0
PROFILE_SLOTS = ("right90", "left90")


def _n(x: float | None, digits: int = 1) -> str:
    return "–" if x is None else f"{x:.{digits}f}".replace(".", ",")


def describe_inputs(inputs: dict[str, Any]) -> str:
    """Örn. '3 foto + 2 profil + video (12,3 sn)'."""
    profiles = sum(1 for slot in PROFILE_SLOTS if slot in inputs)
    text = "3 foto"
    if profiles:
        text += f" + {profiles} profil"
    video = inputs.get("video")
    if video:
        seconds = video.get("seconds")
        text += f" + video ({_n(seconds)} sn)" if seconds else " + video"
    return text


def done_runs(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in payload.get("runs", []) if r.get("status") == "done"]


def person_row(label: str, payload: dict[str, Any]) -> str:
    runs = done_runs(payload)
    total = statistics.median(r["total_s"] for r in runs) if runs else None
    if runs:
        last = runs[-1]
        bits = [f"topoloji {last.get('topology') or '–'}"]
        if last.get("video_frames"):
            bits.append(f"video karesi {last['video_frames']}")
        bits.append("uyarılar: " + (", ".join(last.get("warnings") or []) or "yok"))
        failed = len(payload.get("runs", [])) - len(runs)
        if failed:
            bits.append(f"{failed} tur başarısız")
        note = " · ".join(bits)
    else:
        codes = [r.get("error_code") or r.get("status") for r in payload.get("runs", [])]
        note = "hiçbir tur bitmedi: " + ", ".join(str(c) for c in codes)
    return f"| {label} | {describe_inputs(payload.get('inputs', {}))} | {_n(total)} | {note} |"


def stage_table(payloads: list[dict[str, Any]]) -> list[str]:
    runs = [r for p in payloads for r in done_runs(p)]
    lines = ["| Aşama | Süre (sn): medyan (en kötü) |", "|---|---|"]
    for stage in STAGES:
        values = [r["timings"][stage] for r in runs if stage in (r.get("timings") or {})]
        if values:
            lines.append(f"| {stage} | {_n(statistics.median(values), 2)} ({_n(max(values), 2)}) |")
        else:
            lines.append(f"| {stage} | – |")
    totals = [r["total_s"] for r in runs]
    if totals:
        lines.append(f"| **Toplam** | **{_n(statistics.median(totals))} ({_n(max(totals))})** |")
    else:
        lines.append("| **Toplam** | **–** |")
    return lines


def hardware_line(env: dict[str, Any]) -> str:
    parts = [f"{env.get('os', '?')} ({env.get('machine', '?')})", f"{env.get('cpu_count', '?')} çekirdek"]
    if env.get("ram_gb") is not None:
        parts.append(f"RAM {_n(env['ram_gb'])} GB")
    device = env.get("server_device") or env.get("device")
    parts.append(f"cihaz {device}" + (f" · {env['gpu']}" if env.get("gpu") else ""))
    parts.append(f"doku {env.get('texture_size', '?')} px")
    return "- **Donanım:** " + ", ".join(parts) + "."


def verdict(payloads: list[dict[str, Any]]) -> str:
    runs_all = [r for p in payloads for r in p.get("runs", [])]
    done = [r for p in payloads for r in done_runs(p)]
    if not done:
        return "✖ hiçbir tur bitmedi"
    worst = max(r["total_s"] for r in done)
    if len(done) != len(runs_all):
        return f"✖ {len(runs_all) - len(done)} tur başarısız (bitenlerin en kötüsü {_n(worst)} sn)"
    if worst > LIMIT_S:
        return f"✖ en kötü {_n(worst)} sn > 600 sn"
    return f"✓ {len(done)} turun en kötüsü {_n(worst)} sn ≤ 600 sn (10 dk)"


def render(payloads: list[dict[str, Any]], labels: list[str]) -> str:
    modes = sorted({p.get("mode", "?") for p in payloads})
    out = [f"<!-- demo_timing kipi: {', '.join(modes)} -->", "", "§5.1 satırları:", ""]
    out += [person_row(label, p) for label, p in zip(labels, payloads, strict=True)]
    out += ["", "§5.2:", ""]
    out += stage_table(payloads)
    out.append("")
    out.append(hardware_line(payloads[0].get("env", {})))
    warmups = [p["warmup_s"] for p in payloads if p.get("warmup_s") is not None]
    if warmups:
        out.append(f"- **Ön hazırlık (süreye dahil değil):** sunucu açılışında ısınma {_n(max(warmups))} sn.")
    out += ["", f"10 dk sınırı: {verdict(payloads)}"]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="demo_timing JSON'larını rapor tablolarına çevirir.")
    parser.add_argument("files", nargs="+", type=Path, help="sırayla Kişi 1, 2, 3 ölçüm JSON'ları")
    args = parser.parse_args(argv)
    payloads: list[dict[str, Any]] = []
    for path in args.files:
        try:
            payloads.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"HATA: {path.name} okunamadı ({type(exc).__name__}).", file=sys.stderr)
            return 2
    print(render(payloads, [f"Kişi {i}" for i in range(1, len(payloads) + 1)]))
    return 0


if __name__ == "__main__":
    # Windows'ta Git Bash ya da yönlendirilmiş çıktı cp1254'tür; ✓ ve → yazarken çöker.
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8")
    sys.exit(main())
