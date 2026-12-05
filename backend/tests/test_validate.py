"""/api/validate → fotoğraf kontrolleri (uyar ama kilitleme). Yüz verisi KULLANMAZ: sentetik görüntü + sahte kontrol."""

import io
import re
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api.schemas import Issue
from app.core.errors import MESSAGES, issue
from app.main import create_app

APP_DIR = Path(__file__).resolve().parents[1] / "app"


def _jpeg() -> bytes:
    rgb = np.full((200, 160, 3), 128, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())  # lifespan (ısınma) çalışmaz: yalnız uç sınanır


@pytest.fixture
def fake_quality(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """app.pipeline.quality yerine sahte modül: çağrıları kaydeder, `state` ile yanıtı ayarlanır."""
    state: dict[str, Any] = {"calls": [], "raise": None, "report": None}

    def evaluate(image_rgb: np.ndarray, slot: str | None = None) -> Any:
        state["calls"].append((image_rgb.shape, slot))
        if state["raise"] is not None:
            raise state["raise"]
        return state["report"]

    module = types.ModuleType("app.pipeline.quality")
    module.evaluate = evaluate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "app.pipeline.quality", module)
    return state


def _post(client: TestClient, slot: str | None = None, data: bytes | None = None) -> dict[str, Any]:
    form = {"slot": slot} if slot is not None else {}
    resp = client.post("/api/validate", files={"file": ("a.jpg", data or _jpeg(), "image/jpeg")}, data=form)
    assert resp.status_code == 200
    return resp.json()


def test_kontrol_sonucu_doner_ve_hicbir_sorun_kilitlemez(client: TestClient, fake_quality: dict) -> None:
    fake_quality["report"] = types.SimpleNamespace(
        detected_view="right45",
        yaw=41.2,
        pitch=-3.5,
        issues=[
            Issue(code="FACE_NOT_FOUND", severity="error", message="eski önem derecesiyle gelen sorun"),
            issue("BLURRY"),
        ],
    )
    body = _post(client)  # toplu bırakma: slot yok
    assert fake_quality["calls"] == [((200, 160, 3), None)]
    assert body["detected_view"] == "right45"
    assert body["yaw"] == pytest.approx(41.2) and body["pitch"] == pytest.approx(-3.5)
    assert [i["code"] for i in body["issues"]] == ["FACE_NOT_FOUND", "BLURRY"]
    assert {i["severity"] for i in body["issues"]} == {"warning"}


def test_slot_kontrole_iletilir_gecersiz_slot_tahmine_duser(client: TestClient, fake_quality: dict) -> None:
    fake_quality["report"] = types.SimpleNamespace(detected_view="left45", yaw=-40.0, pitch=0.0, issues=[])
    _post(client, slot="left45")
    _post(client, slot="yukari")
    assert [slot for _, slot in fake_quality["calls"]] == ["left45", None]


@pytest.mark.parametrize(
    "exc", [FileNotFoundError("model yok"), ImportError("mediapipe yok"), RuntimeError("çöktü")]
)
def test_kontrol_kullanilamazsa_uyarisiz_devam(
    client: TestClient, fake_quality: dict, exc: Exception
) -> None:
    fake_quality["raise"] = exc
    body = _post(client, slot="front")
    assert body == {"detected_view": "front", "yaw": None, "pitch": None, "issues": []}


def test_okunamayan_dosya_tek_hata_ve_kontrol_cagrilmaz(client: TestClient, fake_quality: dict) -> None:
    body = _post(client, slot="front", data=b"jpeg degil")
    assert [(i["code"], i["severity"]) for i in body["issues"]] == [("UNSUPPORTED_FILE", "error")]
    assert fake_quality["calls"] == []


def test_yalniz_dosya_ve_is_hatalari_error() -> None:
    errors = {code for code, (severity, _) in MESSAGES.items() if severity == "error"}
    assert errors == {"MISSING_PHOTO", "UNSUPPORTED_FILE", "PIPELINE_FAILED"}


def test_backendin_urettigi_her_kod_sozlesmede() -> None:
    """quality, orkestratör ve uçların kullandığı her kod errors.MESSAGES'ta (→ api.md, types.ts, tr.ts)."""
    source = "\n".join(p.read_text(encoding="utf-8") for p in APP_DIR.rglob("*.py"))
    used = set(re.findall(r"""\b(?:_make_issue|issue|_warn)\(\s*(?:ctx,\s*)?["']([A-Z_]+)["']""", source))
    used |= set(re.findall(r"""\bcode=["']([A-Z_]+)["']""", source))  # elle kurulan Issue(code="...")
    assert {"NOSE_OCCLUDED", "PIPELINE_FAILED", "WRONG_POSE"} <= used  # desen gerçekten bir şey buluyor
    assert used - set(MESSAGES) == set()
