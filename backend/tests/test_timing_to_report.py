"""scripts/timing_to_report.py: demo_timing JSON → rapor tabloları. Yalnız sentetik sayılar."""

import importlib.util
import json
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "timing_to_report.py"
_spec = importlib.util.spec_from_file_location("timing_to_report", SCRIPT)
assert _spec is not None and _spec.loader is not None
ttr = importlib.util.module_from_spec(_spec)
sys.modules["timing_to_report"] = ttr
_spec.loader.exec_module(ttr)


def _run(total: float, status: str = "done", **extra) -> dict:
    timings = {
        "io": 0.5,
        "landmarks": 1.0,
        "fitting": total - 4.0,
        "nose_refine": 1.0,
        "texture": 1.0,
        "export": 0.5,
    }
    return {
        "status": status,
        "total_s": total,
        "timings": timings if status == "done" else {},
        "error_code": None if status == "done" else "FITTING_FAILED",
        "warnings": extra.get("warnings", []),
        "topology": "FLAME",
        "video_frames": extra.get("video_frames"),
    }


def _payload(totals: list[float], video: bool = False, profiles: int = 0, failed: int = 0) -> dict:
    inputs = {
        slot: {"suffix": ".jpg"}
        for slot in ("front", "right45", "left45", "right90", "left90")[: 3 + profiles]
    }
    if video:
        inputs["video"] = {"suffix": ".mp4", "mb": 30.0, "seconds": 12.34}
    runs = [_run(t, video_frames=5 if video else None) for t in totals] + [_run(0, "error")] * failed
    return {
        "mode": "süreç içi",
        "env": {
            "os": "Windows-11",
            "machine": "AMD64",
            "cpu_count": 16,
            "ram_gb": 31.7,
            "device": "cuda",
            "gpu": "RTX 4060 Laptop",
            "texture_size": 2048,
        },
        "inputs": inputs,
        "warmup_s": 14.2,
        "runs": runs,
        "summary": {},
    }


def test_render_fills_report_tables():
    text = ttr.render(
        [_payload([10.0, 12.0, 11.0], video=True, profiles=2), _payload([9.0]), _payload([8.0, 8.5])],
        ["Kişi 1", "Kişi 2", "Kişi 3"],
    )
    assert "| Kişi 1 | 3 foto + 2 profil + video (12,3 sn) | 11,0 | topoloji FLAME · video karesi 5" in text
    assert "| Kişi 2 | 3 foto | 9,0 |" in text
    assert "| fitting | 5,50 (8,00) |" in text  # 6 bitmiş turun medyanı (4…8) ve en kötüsü
    assert "| **Toplam** | **9,5 (12,0)** |" in text  # medyan (9+10)/2
    assert "RTX 4060 Laptop" in text and "RAM 31,7 GB" in text
    assert "ısınma 14,2 sn" in text
    assert "✓ 6 turun en kötüsü 12,0 sn ≤ 600 sn" in text
    assert "_X_" not in text


def test_failed_runs_are_reported_not_hidden():
    text = ttr.render([_payload([10.0], failed=1)], ["Kişi 1"])
    assert "1 tur başarısız" in text
    assert text.splitlines()[-1].startswith("10 dk sınırı: ✖")
    nothing = ttr.render([_payload([], failed=2)], ["Kişi 1"])
    assert "hiçbir tur bitmedi: FITTING_FAILED, FITTING_FAILED" in nothing


def test_main_reads_files(tmp_path, capsys):
    path = tmp_path / "olcum.json"
    path.write_text(json.dumps(_payload([7.0])), encoding="utf-8")
    assert ttr.main([str(path)]) == 0
    assert "| Kişi 1 | 3 foto | 7,0 |" in capsys.readouterr().out
    assert ttr.main([str(tmp_path / "yok.json")]) == 2
