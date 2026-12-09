"""Bileşen denetimi (/api/health) ve make doctor. Yüz verisi ve gerçek model KULLANMAZ: sahte varlık klasörü.

Hackathonda FLAME ve YOLO-pose eksikken akış sessizce yedeğe düşüyordu (benzerlik planı Faz 0.4). Bu testler,
eksik bir bileşenin hafif denetimde kırmızı çıktığını ve doctor'ın sıfır olmayan kodla döndüğünü sınar.
"""

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.core import components
from app.main import create_app

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "doctor.py"
_spec = importlib.util.spec_from_file_location("doctor", SCRIPT)
assert _spec is not None and _spec.loader is not None
doctor = importlib.util.module_from_spec(_spec)
sys.modules["doctor"] = doctor  # dataclass'lar modülü sys.modules'ta arar
_spec.loader.exec_module(doctor)

FLAG_ENVS = (
    "BURUN_ENABLE_FITTING",
    "BURUN_ENABLE_CLASSIFIERS",
    "BURUN_ENABLE_NOSE_REFINE",
    "BURUN_TEXTURE_SIZE",
)


def _assets(
    root: Path,
    *,
    flame: str | None = "flame2023_Open.pkl",
    mediapipe: bool = True,
    weights: tuple[str, ...] = ("best_pose.pt", "best_seg.pt"),
) -> Path:
    for sub in ("flame", "mediapipe", "weights"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    if flame:
        (root / "flame" / flame).write_bytes(b"\0" * 200_000)  # _find_flame_pkl 100 KB'tan küçüğü saymaz
    if mediapipe:
        for name in components.MEDIAPIPE_FILES:
            (root / "mediapipe" / name).write_bytes(b"model")
    for name in weights:
        (root / "weights" / name).write_bytes(b"agirlik")
    return root


@pytest.fixture
def assets(monkeypatch, tmp_path) -> Iterator[Path]:
    """Boş varlık klasörü; paketler kurulu sayılır (testin ortamından bağımsız)."""
    for name in FLAG_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BURUN_ASSETS_DIR", str(tmp_path))
    monkeypatch.setattr(components, "installed", lambda module: True)
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def _by_key(deep: bool = False) -> dict[str, components.ComponentCheck]:
    return {c.key: c for c in components.check_components(deep=deep)}


def test_hepsi_yerindeyse_hafif_denetim_yesil(assets):
    _assets(assets)
    checks = _by_key()
    assert list(checks) == list(components.COMPONENT_KEYS)
    assert all(c.ok for c in checks.values()), checks
    assert checks["flame"].detail == "flame2023_Open.pkl"


def test_eksik_dosyalar_kirmizi_ve_cozumu_soyler(assets):
    _assets(assets, flame=None, mediapipe=False, weights=())
    checks = _by_key()
    assert {k for k, c in checks.items() if not c.ok} == {"flame", "mediapipe", "yolo_pose", "yolo_seg"}
    assert "flame2023_Open.pkl" in checks["flame"].detail
    assert "make models" in checks["mediapipe"].detail
    assert "best_pose.pt" in checks["yolo_pose"].detail


def test_yalniz_hugging_face_aynasi_varsa_flame_eksik(assets):
    _assets(assets, flame="generic_model.pkl")
    flame = _by_key()["flame"]
    assert not flame.ok and "generic_model.pkl" in flame.detail


@pytest.mark.parametrize(
    ("env", "missing"),
    [("BURUN_ENABLE_FITTING", {"flame"}), ("BURUN_ENABLE_CLASSIFIERS", {"yolo_pose", "yolo_seg"})],
)
def test_kapali_anahtar_bileseni_eksik_sayar(assets, monkeypatch, env, missing):
    _assets(assets)
    monkeypatch.setenv(env, "false")
    get_settings.cache_clear()
    checks = _by_key()
    assert {k for k, c in checks.items() if not c.ok} == missing
    assert all(env in checks[k].detail for k in missing)


def test_ultralytics_yoksa_yolo_calismaz(assets, monkeypatch):
    _assets(assets)
    monkeypatch.setattr(components, "installed", lambda module: module != "ultralytics")
    checks = _by_key()
    assert {k for k, c in checks.items() if not c.ok} == {"ultralytics", "yolo_pose", "yolo_seg"}


def test_denetim_cokerse_bilesen_eksik_sayilir(assets, monkeypatch):
    _assets(assets)

    def boom(deep: bool) -> components.ComponentCheck:
        raise RuntimeError("sahte")

    monkeypatch.setattr(components, "_check_flame", boom)
    flame = _by_key()["flame"]
    assert not flame.ok and "denetlenemedi" in flame.detail


def test_health_bilesenleri_dondurur(assets):
    _assets(assets, weights=("best_seg.pt",))
    body = TestClient(create_app()).get("/api/health").json()
    assert set(body["components"]) == set(components.COMPONENT_KEYS)
    assert body["components"]["yolo_pose"]["ok"] is False
    assert body["components"]["flame"] == {"ok": True, "detail": "flame2023_Open.pkl"}


# ------------------------------------------------------------------ make doctor


@pytest.fixture
def quiet_doctor(monkeypatch) -> None:
    """Cihaz ve git kancası satırları makineye bağlı: sabitlenir."""
    monkeypatch.setattr(doctor, "device_row", lambda: doctor.Row(doctor.OK, "Cihaz", "cpu"))
    monkeypatch.setattr(doctor, "hooks_row", lambda: doctor.Row(doctor.OK, "Git kancaları", "scripts/hooks"))


def test_doctor_eksik_varsa_1_doner(assets, quiet_doctor, capsys):
    _assets(assets, weights=())
    assert doctor.main(["--hafif"]) == 1
    out = capsys.readouterr().out
    assert "✖ YOLO-pose" in out and "profil" in out and "Sonuç: 2 eksik" in out


def test_doctor_hepsi_yerindeyse_0_doner(assets, quiet_doctor, capsys):
    _assets(assets)
    assert doctor.main(["--hafif"]) == 0
    assert "Sonuç: hazır" in capsys.readouterr().out


def test_doctor_ayar_sapmasi_not(assets, quiet_doctor, monkeypatch, capsys):
    _assets(assets)
    monkeypatch.setenv("BURUN_TEXTURE_SIZE", "2048")
    monkeypatch.setenv("BURUN_ENABLE_NOSE_REFINE", "true")  # varsayılan kapalı: açmak sapmadır, hata değil
    get_settings.cache_clear()
    assert doctor.main(["--hafif"]) == 0
    out = capsys.readouterr().out
    assert "! Ayar" in out and "BURUN_TEXTURE_SIZE=2048" in out
    assert "BURUN_ENABLE_NOSE_REFINE=True (varsayılan False)" in out and "✖ Ayar" not in out
