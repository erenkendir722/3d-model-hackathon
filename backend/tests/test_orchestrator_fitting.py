"""Orkestratörün oturtma bağlantısı ve yedek zinciri. Yüz verisi KULLANMAZ: Ayhan'ın modülleri sahteyle değiştirilir.

Gerçek oturtma (FLAME dosyası, MediaPipe) burada çalışmaz; yalnız orkestratörün sözleşmesi sınanır:
hangi sonuçta hangi geometri, kamera, pivot ve uyarı çıkar, hangi hatada hangi yedeğe düşülür.
"""

import hashlib
import json
import sys
import threading
import types
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError, Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from app.config import Settings, get_settings
from app.pipeline import orchestrator
from app.pipeline.io import LoadedImage
from app.pipeline.orchestrator import Context, JobInputs

PIVOT = {"nasion": [0.0, 0.03, 0.09], "pronasale": [0.0, 0.0, 0.11], "subnasale": [0.0, -0.015, 0.095]}


@pytest.fixture(autouse=True)
def _settings(monkeypatch) -> Iterator[None]:
    monkeypatch.setitem(Settings.model_config, "env_file", None)  # geliştiricinin .env'i testlere karışmasın
    monkeypatch.delenv("BURUN_ENABLE_FITTING", raising=False)
    monkeypatch.delenv("BURUN_ENABLE_EYELID_FIT", raising=False)
    monkeypatch.delenv("BURUN_SCAN_DIR", raising=False)
    monkeypatch.setenv("BURUN_SCAN_ROOT", "/yok")  # makinedeki gerçek taramalar testlere karışmasın
    monkeypatch.setenv("BURUN_ENABLE_NOSE_REFINE", "true")  # varsayılan kapalı; buradaki testler ince ayar yolunu sınar
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _head(scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Kafa boyutunda küçük bir mesh (yer tutucu elipsoit); oturtma çıktısı yerine."""
    verts, faces = orchestrator._ellipsoid_head(12, 16)
    return np.array(verts) * scale, np.array(faces)


def _camera(view: str) -> dict[str, Any]:
    return {
        "view": view,
        "K": [[1000, 0, 400], [0, 1000, 500], [0, 0, 1]],
        "R": np.eye(3).tolist(),
        "t": [0, 0, 0.5],
        "width": 800,
        "height": 1000,
    }


def _context(*slots: str) -> Context:
    rgb = np.zeros((40, 30, 3), dtype=np.uint8)
    ctx = Context(inputs=JobInputs(photos={s: Path(f"{s}.jpg") for s in slots}))
    ctx.images = {s: LoadedImage(rgb=rgb, focal_35mm=None, original_size=(30, 40)) for s in slots}
    return ctx


def _fit(**overrides: Any) -> SimpleNamespace:
    """fit_multiview'in FitResult'ı gibi; `overrides` alanları ezer."""
    v, f = _head()
    fields: dict[str, Any] = {
        "vertices": v,
        "faces": f,
        "cameras": [_camera("front"), _camera("right45")],
        "all_cameras": {
            "front": _camera("front"),
            "right45": _camera("right45"),
            "video_3": _camera("video_3"),
        },
        "pivot": PIVOT,
        "video_views_used": 1,
        "reproj_error_px": 1.5,
    }
    return SimpleNamespace(**{**fields, **overrides})


def _install(
    monkeypatch,
    *,
    detect: Callable[..., Any] | None = None,
    fit: Callable[..., Any] | None = None,
    refine: Callable[..., Any] | None = None,
    pivot: Callable[[np.ndarray], dict] | None = None,
    eyelids: Callable[..., Any] | None = None,
) -> None:
    """Ayhan'ın modüllerini sahteleriyle değiştirir (verilmeyen fonksiyon modülde yoktur → ImportError)."""
    modules = {
        "app.pipeline.landmarks": {"detect_with_fallback": detect},
        "app.pipeline.fitting": {"fit_multiview": fit, "refine_nose": refine, "fit_eyelids": eyelids},
        "app.pipeline.flame": {"flame_pivot": pivot},
    }
    for name, functions in modules.items():
        module = types.ModuleType(name)
        for attr, fn in functions.items():
            if fn is not None:
                setattr(module, attr, fn)
        monkeypatch.setitem(sys.modules, name, module)


def _boom(*_: Any, **__: Any) -> Any:
    raise RuntimeError("sahte hata")


# ------------------------------------------------------------------ landmarks


def test_on_fotografta_yuz_yoksa_uyari_doner_akis_surer(monkeypatch):
    _install(monkeypatch, detect=lambda rgb, slot: None)
    ctx = _context("front", "right45")
    orchestrator._run_landmarks(ctx)
    assert [(w.code, w.severity) for w in ctx.warnings] == [("FACE_NOT_FOUND", "warning")]
    assert ctx.observations == {"front": None, "right45": None}


def test_landmarks_alani_yedege_iletir(monkeypatch):
    """Yedek (YOLO-pose) yalnız profilde denenir: landmarks alan adını bilmeli."""
    seen: list[str] = []
    _install(monkeypatch, detect=lambda rgb, slot: seen.append(slot))
    ctx = _context("front", "right90")
    orchestrator._run_landmarks(ctx)
    assert seen == ["front", "right90"]


def test_landmarks_hatasi_yuz_yok_sayilmaz(monkeypatch):
    _install(monkeypatch, detect=_boom)
    ctx = _context("front")
    orchestrator._run_landmarks(ctx)
    # hata "yüz yok" sayılmaz (uyarı yok); görünüm gözlemsiz işaretlenir
    assert ctx.warnings == [] and ctx.observations == {"front": None}


def test_modul_yoksa_landmarks_ve_oturtma_atlanir(monkeypatch):
    _install(monkeypatch)  # detect / fit_multiview yok (temel kurulum ya da Ayhan'ın kodu henüz yok)
    ctx = _context("front")
    orchestrator._run_landmarks(ctx)
    orchestrator._run_fitting(ctx)
    orchestrator._run_nose_refine(ctx)
    assert ctx.vertices is None and ctx.topology == "PLACEHOLDER" and ctx.warnings == []


# ------------------------------------------------------------------ oturtma


def test_oturtma_basarili_flame_geometri_kamera_pivot(monkeypatch):
    seen: dict[str, Any] = {}

    def fit(images, observations, video_frames):
        seen.update(images=images, observations=observations, video_frames=video_frames)
        return _fit()

    _install(monkeypatch, fit=fit)
    ctx = _context("front", "right45")
    ctx.observations = {"front": "gözlem", "right45": "gözlem"}
    orchestrator._run_fitting(ctx)

    assert seen["images"] is ctx.images and seen["observations"] == ctx.observations
    assert ctx.topology == "FLAME2023" and ctx.vertices is not None and ctx.fit is not None
    # fotoğraf kameraları sırasıyla, ardından yalnız video kameraları (fotoğraflar iki kez girmez)
    assert [c["view"] for c in ctx.cameras] == ["front", "right45", "video_3"]
    assert ctx.pivot == PIVOT


def test_tahmini_profil_kamerasi_doku_ve_bindirmeden_cikar(monkeypatch):
    cameras = [_camera("front"), _camera("right45"), _camera("right90")]
    _install(monkeypatch, fit=lambda *a: _fit(cameras=cameras))
    ctx = _context("front", "right45", "right90")
    ctx.observations = {"front": "gözlem", "right45": "gözlem", "right90": None}  # profilde yüz yok
    orchestrator._run_fitting(ctx)
    assert [c["view"] for c in ctx.cameras] == ["front", "right45", "video_3"]


@pytest.mark.parametrize(
    "bad",
    [
        {"vertices": np.full((10, 3), np.nan)},  # NaN
        {"vertices": _head(10.0)[0]},  # 2 m'lik kafa: ölçek kaçmış
        {"vertices": _head(0.1)[0]},  # 2 cm'lik kafa
        {"faces": np.array([[0, 1, 99999]])},  # indeks taşması
        {"vertices": np.zeros((5, 2))},  # biçim
    ],
)
def test_akla_yatkin_olmayan_oturtma_yer_tutucuya_duser(monkeypatch, bad):
    _install(monkeypatch, fit=lambda *a: _fit(**bad))
    ctx = _context("front")
    orchestrator._run_fitting(ctx)
    assert ctx.vertices is None and ctx.fit is None and ctx.topology == "PLACEHOLDER"


@pytest.mark.parametrize("error", [RuntimeError("çöktü"), FileNotFoundError("FLAME yok")])
def test_oturtma_hatasi_yer_tutucuya_duser(monkeypatch, error):
    def fit(*_):
        raise error

    _install(monkeypatch, fit=fit)
    ctx = _context("front")
    orchestrator._run_fitting(ctx)
    assert ctx.vertices is None and ctx.topology == "PLACEHOLDER"


def test_bozuk_pivot_bos_doner(monkeypatch):
    _install(monkeypatch, fit=lambda *a: _fit(pivot={"nasion": [0, 0]}))
    ctx = _context("front")
    orchestrator._run_fitting(ctx)
    assert ctx.topology == "FLAME2023" and ctx.pivot == {}


def test_acil_durum_anahtari_oturtmayi_kapatir(monkeypatch):
    monkeypatch.setenv("BURUN_ENABLE_FITTING", "false")
    get_settings.cache_clear()
    called = []
    _install(monkeypatch, detect=lambda *a: called.append("detect"), fit=lambda *a: called.append("fit"))
    ctx = _context("front")
    orchestrator._run_landmarks(ctx)
    orchestrator._run_fitting(ctx)
    assert called == [] and ctx.vertices is None


# ------------------------------------------------------------------ göz kapakları


def _lids(fit: Any, observations: Any) -> SimpleNamespace:
    return SimpleNamespace(
        vertices=np.asarray(fit.vertices) + 0.001,
        amounts_mm={"right": (2.0, 0.5), "left": (1.5, 0.0)},
        views=["front"],
        residual_before_mm=1.2,
        residual_after_mm=0.3,
        pushed_vertices=0,
    )


def test_kapak_oturtmasi_vertexi_ve_pivotu_gunceller(monkeypatch):
    seen: dict[str, Any] = {}

    def eyelids(fit, observations):
        seen.update(fit=fit, observations=observations)
        return _lids(fit, observations)

    lid_pivot = {**PIVOT, "nasion": [0.0, 0.031, 0.09]}
    _install(monkeypatch, fit=lambda *a: _fit(), eyelids=eyelids, pivot=lambda v: lid_pivot)
    ctx = _context("front")
    ctx.observations = {"front": "gözlem"}
    orchestrator._run_fitting(ctx)

    assert seen["observations"] is ctx.observations
    assert np.allclose(ctx.vertices, _fit().vertices + 0.001)
    assert ctx.fit.vertices is ctx.vertices  # sonraki aşamalar (burun ince ayarı) yeni kapaklarla çalışır
    assert seen["fit"].vertices is not ctx.vertices  # oturtma sonucu yerinde değişmez
    assert ctx.pivot == lid_pivot and ctx.warnings == []


@pytest.mark.parametrize("eyelids", [_boom, lambda fit, observations: None])
def test_kapak_oturtmasi_olmazsa_oturtmanin_kapaklari_kalir(monkeypatch, eyelids):
    _install(monkeypatch, fit=lambda *a: _fit(), eyelids=eyelids, pivot=lambda v: {})
    ctx = _context("front")
    orchestrator._run_fitting(ctx)
    assert np.allclose(ctx.vertices, _fit().vertices) and ctx.pivot == PIVOT and ctx.warnings == []


def test_kapak_oturtmasi_kapaliysa_calismaz(monkeypatch):
    monkeypatch.setenv("BURUN_ENABLE_EYELID_FIT", "false")
    get_settings.cache_clear()
    called: list[str] = []
    _install(
        monkeypatch, fit=lambda *a: _fit(), eyelids=lambda *a: called.append("kapak"), pivot=lambda v: {}
    )
    ctx = _context("front")
    orchestrator._run_fitting(ctx)
    assert called == [] and np.allclose(ctx.vertices, _fit().vertices)


# ------------------------------------------------------------------ taramanın saçı (Faz 2.8)


def _hair(
    vertices: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    head_offset: np.ndarray | None = None,
    line_distance: np.ndarray | None = None,
) -> SimpleNamespace:
    """scan_hair'in HairMesh'i gibi: kafanın biraz dışında bir mesh."""
    v, f = _head(1.05)
    return SimpleNamespace(
        vertices=(v if vertices is None else vertices).astype(np.float32),
        faces=f if faces is None else faces,
        colors=np.full((len(v), 3), 40, np.uint8),
        info={},
        head_offset=head_offset,
        scan=None,
        alpha=None,
        line_distance=line_distance,
        uvs=None,
        texture_jpeg=None,
    )


def _install_hair(monkeypatch, tmp_path, scan_hair: Callable[..., Any]) -> None:
    module = types.ModuleType("app.pipeline.scan.hair")
    module.scan_hair = scan_hair  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "app.pipeline.scan.hair", module)
    monkeypatch.setattr(orchestrator, "_prepare_texture", lambda ctx: None)  # maskeler burada çıkarılmasın
    monkeypatch.setenv("BURUN_SCAN_DIR", str(tmp_path))
    get_settings.cache_clear()


def test_tarama_verilince_sac_eklenir_kafa_degismez(monkeypatch, tmp_path):
    seen: list[Any] = []
    _install_hair(monkeypatch, tmp_path, lambda *args: seen.append(args) or _hair())
    _install(monkeypatch, fit=lambda *a: _fit(), pivot=lambda v: {})
    ctx = _context("front")
    orchestrator._run_fitting(ctx)
    ((work, vertices, faces),) = seen
    assert work == tmp_path and vertices is ctx.fit.vertices and faces is ctx.fit.faces
    assert ctx.hair is not None and ctx.warnings == []
    assert np.array_equal(ctx.vertices, _fit().vertices) and ctx.pivot == PIVOT


@pytest.mark.parametrize(
    "scan_hair",
    [
        _boom,
        lambda *a: _hair(faces=np.zeros((0, 3), np.int64)),
        lambda *a: _hair(vertices=np.full_like(_head()[0], np.nan)),
        lambda *a: _hair(head_offset=np.full_like(_head()[0], np.nan)),
        lambda *a: _hair(head_offset=np.zeros((3, 3))),  # başka topoloji
    ],
)
def test_sac_cikmazsa_model_sacsiz_ve_uyarir(monkeypatch, tmp_path, scan_hair):
    _install_hair(monkeypatch, tmp_path, scan_hair)
    _install(monkeypatch, fit=lambda *a: _fit(), pivot=lambda v: {})
    ctx = _context("front")
    orchestrator._run_fitting(ctx)
    assert ctx.hair is None and _codes(ctx) == ["HAIR_NOT_USED"]
    assert np.array_equal(ctx.vertices, _fit().vertices) and ctx.topology == "FLAME2023"


def test_ortalama_yuze_sac_eklenmez(monkeypatch, tmp_path):
    seen: list[Any] = []
    _install_hair(monkeypatch, tmp_path, lambda *args: seen.append(args) or _hair())
    _install(monkeypatch, fit=lambda *a: _fit(used_template=True), pivot=lambda v: {})
    ctx = _context("front")
    orchestrator._run_fitting(ctx)
    assert seen == [] and ctx.hair is None and _codes(ctx) == ["AVERAGE_FACE", "HAIR_NOT_USED"]


def _finished_scan(work: Path, content: bytes) -> Path:
    """`make scan`in bıraktığı durum dosyası (scan/run.py); taramanın kendisi yok."""
    from app.pipeline.scan.run import STATE_FILE, STEPS

    work.mkdir(parents=True)
    state = {"video": hashlib.sha256(content).hexdigest(), "steps": {name: {} for name in STEPS}}
    (work / STATE_FILE).write_text(json.dumps(state), encoding="utf-8")
    return work


@pytest.mark.parametrize("person", ["a", "b", None])
def test_her_video_kendi_taramasinin_sacini_alir(monkeypatch, tmp_path, person):
    """Ayar verilmeden: a'nın videosuna a'nın saçı, b'ninkine b'nin; taraması olmayan videoya hiçbiri, uyarısız."""
    seen: list[Any] = []
    _install_hair(monkeypatch, tmp_path, lambda *args: seen.append(args[0]) or _hair())
    monkeypatch.delenv("BURUN_SCAN_DIR")
    monkeypatch.setenv("BURUN_SCAN_ROOT", str(tmp_path / "eval"))
    get_settings.cache_clear()
    scans = {k: _finished_scan(tmp_path / "eval" / k / "_tarama" / "video", k.encode()) for k in ("a", "b")}
    _install(monkeypatch, fit=lambda *a: _fit(), pivot=lambda v: {})
    ctx = _context("front")
    ctx.inputs.video = tmp_path / "video.mp4"
    ctx.inputs.video.write_bytes((person or "taramasi olmayan").encode())
    orchestrator._run_fitting(ctx)
    assert seen == ([scans[person]] if person else [])
    assert (ctx.hair is not None) == bool(person) and ctx.warnings == []


def test_tarama_aranirken_hata_akisi_durdurmaz(monkeypatch, tmp_path):
    _install_hair(monkeypatch, tmp_path, lambda *a: _hair())
    monkeypatch.delenv("BURUN_SCAN_DIR")
    monkeypatch.setenv("BURUN_SCAN_ROOT", str(tmp_path / "eval"))
    get_settings.cache_clear()
    _finished_scan(tmp_path / "eval" / "a" / "_tarama" / "video", b"a")
    _install(monkeypatch, fit=lambda *a: _fit(), pivot=lambda v: {})
    ctx = _context("front")
    ctx.inputs.video = tmp_path / "silinmis.mp4"
    orchestrator._run_fitting(ctx)
    assert ctx.hair is None and _codes(ctx) == ["HAIR_NOT_USED"] and ctx.topology == "FLAME2023"


def test_videonun_kareleri_taramadaki_kopyadan_gelir(monkeypatch, tmp_path):
    """Taraması olan video ikinci kez çözülmez; tarama iş boyunca bir kez aranır. Kopya kullanılamazsa video çözülür."""
    from app.pipeline.io import VideoFrame
    from app.pipeline.scan import cache, run

    monkeypatch.delenv("BURUN_SCAN_DIR", raising=False)
    monkeypatch.setenv("BURUN_SCAN_ROOT", str(tmp_path / "eval"))
    get_settings.cache_clear()
    work = _finished_scan(tmp_path / "eval" / "a" / "_tarama" / "video", b"a")
    find, looked = run.find_scan, []
    monkeypatch.setattr(run, "find_scan", lambda *a: looked.append(a) or find(*a))
    frame = lambda i: VideoFrame(np.full((4, 4, 3), i, np.uint8), i, 0.1 * i, 1.0)
    used: list[Any] = []
    monkeypatch.setattr(cache, "video_frames", lambda *a, **k: used.append(a) or [frame(1)])
    monkeypatch.setattr(orchestrator, "extract_video_frames", lambda *a, **k: [frame(2)])

    def frames(content: bytes) -> tuple[list[int], Context]:
        ctx = Context(inputs=JobInputs(photos={}, video=tmp_path / "video.mp4"))
        ctx.inputs.video.write_bytes(content)
        orchestrator._stage_io(ctx)
        return [f.index for f in ctx.video_frames], ctx

    got, ctx = frames(b"a")
    assert got == [1] and used == [(work, ctx.inputs.video)] and ctx.warnings == []
    assert orchestrator._job_scan(ctx) == work and len(looked) == 1
    assert frames(b"baska video")[0] == [2] and len(used) == 1
    monkeypatch.setattr(cache, "video_frames", _boom)
    got, ctx = frames(b"a")
    assert got == [2] and ctx.warnings == []
    monkeypatch.setenv("BURUN_SCAN_DIR", str(work))  # elle verilen tarama başka bir videonun olabilir
    get_settings.cache_clear()
    assert frames(b"a")[0] == [2]


def test_tarama_verilmezse_sac_denenmez(monkeypatch, tmp_path):
    _install_hair(monkeypatch, tmp_path, _boom)
    monkeypatch.delenv("BURUN_SCAN_DIR")
    get_settings.cache_clear()
    _install(monkeypatch, fit=lambda *a: _fit(), pivot=lambda v: {})
    ctx = _context("front")
    orchestrator._run_fitting(ctx)
    assert ctx.hair is None and ctx.warnings == []


def test_sacli_glb_yazilamazsa_sacsiz_yazilir(monkeypatch, tmp_path):
    written: list[Any] = []

    def write_glb(path, mesh, jpeg, hair=None):
        if hair is not None:
            raise ValueError("sahte hata")
        written.append(path.name)
        return b"glb"

    monkeypatch.setattr(orchestrator.export, "write_glb", write_glb)
    monkeypatch.setattr(orchestrator.export, "write_zip", lambda *args: written.append(args[4]))
    ctx = _context("front")
    ctx.mesh, ctx.texture_jpeg, ctx.hair = SimpleNamespace(), b"jpeg", _hair()
    orchestrator._stage_export(ctx, tmp_path)
    assert written == ["model.glb", None] and _codes(ctx) == ["HAIR_NOT_USED"]


@pytest.mark.parametrize("hair_fails", [False, True])
def test_arka_koseler_yalniz_sacli_glbde_iceri_alinir(monkeypatch, tmp_path, hair_fails):
    """Kayma dışa aktarımda uygulanır: kaynak geometri (kameralar) değişmez. Saçlı GLB yazılamazsa kafa da eski
    hâlindedir. UV dikişinde çoğalan vertex'ler kaynağıyla kayar."""
    written: list[Any] = []

    def write_glb(path, mesh, jpeg, hair=None):
        if hair is not None and hair_fails:
            raise ValueError("sahte hata")
        written.append((mesh, hair))
        return b"glb"

    monkeypatch.setattr(orchestrator.export, "write_glb", write_glb)
    monkeypatch.setattr(
        orchestrator.export, "write_zip", lambda path, mesh, jpeg, glb, hair: written.append((mesh, hair))
    )
    ctx = _context("front")
    ctx.vertices, ctx.faces = _head()
    before = ctx.vertices.copy()
    at = np.r_[np.arange(len(before)), 5]  # son vertex 5'in kopyası
    ctx.mesh = orchestrator.export.MeshData(
        before[at], ctx.faces, np.zeros((len(at), 2)), at, np.zeros((len(at), 3))
    )
    offset = np.zeros_like(before)
    offset[5] = [0.0, 0.0, 0.004]
    ctx.texture_jpeg, ctx.hair = b"jpeg", _hair(head_offset=offset)

    orchestrator._stage_export(ctx, tmp_path)

    assert np.array_equal(ctx.vertices, before) and np.array_equal(ctx.mesh.vertices, before[at])
    assert len(written) == 2  # GLB ve zip aynı kafayla
    for mesh, hair in written:
        if hair_fails:
            assert mesh is ctx.mesh and hair is None
        else:
            assert np.array_equal(mesh.vertices, (before + offset)[at]) and hair is not None
            normals = orchestrator.export.vertex_normals(before + offset, ctx.faces)
            assert np.array_equal(mesh.normals, normals[at])
    assert _codes(ctx) == (["HAIR_NOT_USED"] if hair_fails else [])


# ------------------------------------------------------------------ burun ince ayarı


def _fitted(monkeypatch, refine: Callable[..., Any] | None, pivot: Callable | None = None) -> Context:
    _install(
        monkeypatch,
        fit=lambda *a: _fit(),
        refine=refine,
        pivot=pivot or (lambda v: {**PIVOT, "nasion": [0, 1e-3, 0.1]}),
    )
    ctx = _context("front", "right45", "right90")
    ctx.observations = {"front": "gözlem", "right45": "gözlem", "right90": None}  # profilde yüz yok
    orchestrator._run_fitting(ctx)
    assert ctx.fit is not None
    return ctx


def _refined(vertices: np.ndarray, before: float | None = 2.0, after: float | None = 1.0) -> SimpleNamespace:
    return SimpleNamespace(
        vertices=vertices,
        cameras=[_camera("front"), _camera("right90")],
        contour_error_before_mm=before,
        contour_error_after_mm=after,
    )


def test_ince_ayar_burnu_ve_pivotu_gunceller(monkeypatch):
    moved = _head()[0] + [0, 0, 0.001]
    seen: dict[str, Any] = {}

    def refine(fit, images, observations):
        seen["slots"] = sorted(images)
        return _refined(moved)

    ctx = _fitted(monkeypatch, refine=refine)
    orchestrator._run_nose_refine(ctx)
    np.testing.assert_allclose(ctx.vertices, moved)
    assert ctx.pivot["nasion"] == [0, 1e-3, 0.1]  # son burundan tazelendi
    # gözlemsiz profil de ince ayara gider: kamerasını refine_nose silüete benzerlikle hizalar
    assert seen["slots"] == ["front", "right45", "right90"]
    # ince ayarın fotoğraf kameraları (tahmini right90 çıkar) + oturtmanın video kameraları
    assert [c["view"] for c in ctx.cameras] == ["front", "video_3"]


@pytest.mark.parametrize(
    "refine",
    [
        _boom,
        lambda *a: _refined(_head()[0][:10]),  # vertex sayısı değişti
        lambda *a: _refined(np.full_like(_head()[0], np.nan)),
        lambda *a: _refined(_head()[0] + 0.001, before=1.0, after=2.0),  # profil hatası büyüdü
    ],
)
def test_ince_ayar_basarisizsa_oturtmanin_burnu_kalir(monkeypatch, refine):
    ctx = _fitted(monkeypatch, refine=refine)
    fitted_vertices, fitted_cameras = ctx.vertices.copy(), list(ctx.cameras)
    orchestrator._run_nose_refine(ctx)
    np.testing.assert_array_equal(ctx.vertices, fitted_vertices)
    assert ctx.cameras == fitted_cameras and ctx.pivot == PIVOT


@pytest.mark.parametrize("value", ["false", None])  # None: varsayılan (kapalı)
def test_ince_ayar_kapaliysa_calismaz(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("BURUN_ENABLE_NOSE_REFINE", raising=False)
    else:
        monkeypatch.setenv("BURUN_ENABLE_NOSE_REFINE", value)
    get_settings.cache_clear()
    calls = []
    ctx = _fitted(monkeypatch, refine=lambda *a: calls.append(1))
    orchestrator._run_nose_refine(ctx)
    assert calls == []


def test_oturtma_yoksa_ince_ayar_calismaz(monkeypatch):
    calls = []
    _install(monkeypatch, refine=lambda *a: calls.append(1))
    ctx = _context("front")
    orchestrator._run_nose_refine(ctx)
    assert calls == []


# ------------------------------------------------------------------ yedek yol uyarıları (Faz 0.4)


def _codes(ctx: Context) -> list[str]:
    return [w.code for w in ctx.warnings]


def _no_bake(monkeypatch) -> None:
    """Doku hesaplanmasın: yalnız geometri seçimi ve uyarılar sınanır."""
    monkeypatch.setattr(orchestrator, "_bake", lambda ctx: None)


def test_yer_tutucu_kafa_uyarisi(monkeypatch):
    _install(monkeypatch)  # landmarks ve oturtma modülü yok
    ctx = _context("front")
    orchestrator._run_landmarks(ctx)
    orchestrator._run_fitting(ctx)
    _no_bake(monkeypatch)
    orchestrator._stage_texture(ctx)
    assert ctx.topology == "PLACEHOLDER" and _codes(ctx) == ["PLACEHOLDER_HEAD"]


def test_ortalama_yuz_uyarisi_gorunum_dususunu_kapsar(monkeypatch):
    _install(monkeypatch, fit=lambda *a: _fit(used_template=True, estimated_views=["front"]))
    ctx = _context("front", "right45", "right90")
    ctx.observations = {"front": None, "right45": None, "right90": None}
    orchestrator._run_fitting(ctx)
    assert ctx.topology == "FLAME2023" and _codes(ctx) == ["AVERAGE_FACE"]


@pytest.mark.parametrize(
    ("observations", "estimated", "expected"),
    [
        ({"front": "g", "right45": "g", "right90": None}, [], ["PROFILE_DROPPED"]),  # yüz noktası yok
        ({"front": "g", "right45": "g", "right90": "g"}, ["right90"], ["PROFILE_DROPPED"]),  # kamera varsayım
        ({"front": "g", "right45": None, "right90": "g"}, [], ["OBLIQUE_DROPPED"]),
        ({"front": "g", "right45": "g", "right90": "g"}, [], []),
    ],
)
def test_yuzu_bulunamayan_gorunum_uyarisi(monkeypatch, observations, estimated, expected):
    _install(monkeypatch, fit=lambda *a: _fit(estimated_views=estimated))
    ctx = _context("front", "right45", "right90")
    ctx.observations = observations
    orchestrator._run_fitting(ctx)
    assert _codes(ctx) == expected


def _jpeg(path: Path) -> Path:
    from PIL import Image

    Image.new("RGB", (64, 80), (150, 110, 95)).save(path)
    return path


def test_okunamayan_profil_ve_video_uyarisi(tmp_path):
    ok = _jpeg(tmp_path / "front.jpg")
    bad = tmp_path / "right90.jpg"
    bad.write_bytes(b"fotograf degil")
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video degil")
    photos = {"front": ok, "right45": ok, "left45": ok, "right90": bad}
    ctx = Context(inputs=JobInputs(photos=photos, video=video))
    orchestrator._stage_io(ctx)
    assert "right90" not in ctx.images and ctx.video_frames == []
    assert _codes(ctx) == ["PROFILE_DROPPED", "VIDEO_NOT_USED"]


@pytest.mark.parametrize(("video_cameras", "expected"), [(False, ["VIDEO_NOT_USED"]), (True, [])])
def test_karesi_kullanilmayan_video_uyarisi(monkeypatch, video_cameras, expected):
    all_cameras = {"front": _camera("front"), **({"video_3": _camera("video_3")} if video_cameras else {})}
    _install(monkeypatch, fit=lambda *a: _fit(all_cameras=all_cameras))
    ctx = _context("front")
    ctx.inputs.video = Path("video.mp4")
    ctx.observations = {"front": "gözlem"}
    orchestrator._run_fitting(ctx)
    _no_bake(monkeypatch)
    orchestrator._stage_texture(ctx)
    assert _codes(ctx) == expected


def test_ince_ayar_reddi_ve_basarisi_uyarisi(monkeypatch):
    base = _head()[0]
    rejected = _fitted(monkeypatch, refine=lambda *a: SimpleNamespace(**vars(_refined(base)), accepted=False))
    orchestrator._run_nose_refine(rejected)
    assert "NOSE_REFINE_REJECTED" in _codes(rejected)
    accepted = _fitted(monkeypatch, refine=lambda *a: _refined(base + [0, 0, 0.001]))
    orchestrator._run_nose_refine(accepted)
    assert "NOSE_REFINE_REJECTED" not in _codes(accepted)


@pytest.mark.parametrize(("used", "expected"), [(["right90"], False), ([], True), (None, False)])
def test_silueti_kullanilmayan_profil_uyarisi(monkeypatch, used, expected):
    """profiles_used'da olmayan yüklü profil: hiza tutmadı. Alan yoksa (eski sonuç) denetim atlanır."""

    def refine(*_):
        result = _refined(_head()[0] + [0, 0, 0.001])
        if used is not None:
            result.profiles_used = used
        return result

    ctx = _fitted(monkeypatch, refine=refine)
    orchestrator._run_nose_refine(ctx)
    assert ("PROFILE_MISALIGNED" in _codes(ctx)) is expected


def test_doku_yedegi_uyarisi(monkeypatch):
    ctx = _context("front")
    monkeypatch.setattr(orchestrator, "_bake", _boom)
    used: list[str] = []
    monkeypatch.setattr(orchestrator, "_front_projection_texture", lambda c: used.append("ön izdüşüm"))
    orchestrator._stage_texture(ctx)
    assert used == ["ön izdüşüm"] and _codes(ctx) == ["PLACEHOLDER_HEAD", "TEXTURE_FALLBACK"]


@pytest.mark.parametrize(
    ("segment_fails", "degraded", "expected"),
    [(True, [], ["SEGMENTATION_MISSING"]), (False, ["multiband"], ["TEXTURE_DEGRADED"]), (False, [], [])],
)
def test_maske_ve_doku_ic_adim_uyarisi(monkeypatch, segment_fails, degraded, expected):
    pytest.importorskip("xatlas")
    monkeypatch.setenv("BURUN_TEXTURE_SIZE", "1024")  # atlas ≤ 1600 px: yüksek çözünürlüklü kaynak aranmaz
    get_settings.cache_clear()

    def segment(image, use_yolo=True):
        if segment_fails:
            raise RuntimeError("maske (sahte)")
        return SimpleNamespace(person=None)

    monkeypatch.setattr("app.pipeline.segmentation.segment", segment)
    baked = SimpleNamespace(jpeg=b"j", degraded=degraded)
    monkeypatch.setattr(orchestrator, "bake_texture", lambda *a, **k: baked)
    ctx = _context("front")
    orchestrator._placeholder_geometry(ctx)
    ctx.warnings.clear()
    orchestrator._bake(ctx)
    assert _codes(ctx) == expected


@pytest.mark.parametrize("with_hair", [False, True])
def test_sacli_modelde_doku_kaymis_kafaya_piser(monkeypatch, with_hair):
    """Kulaklar taramadaki yerine kayınca fotoğraf oradan okunur; kaynak geometri yine kaymamıştır."""
    pytest.importorskip("xatlas")
    monkeypatch.setenv("BURUN_TEXTURE_SIZE", "1024")
    get_settings.cache_clear()
    monkeypatch.setattr("app.pipeline.segmentation.segment", lambda *a, **k: SimpleNamespace(person=None))
    baked: list[np.ndarray] = []
    monkeypatch.setattr(
        orchestrator,
        "bake_texture",
        lambda v, *a, **k: baked.append(v) or SimpleNamespace(jpeg=b"j", degraded=[]),
    )
    ctx = _context("front")
    orchestrator._placeholder_geometry(ctx)
    before = ctx.vertices.copy()
    offset = np.zeros_like(before)
    offset[5] = [0.0, 0.006, 0.003]
    ctx.hair = _hair(head_offset=offset) if with_hair else None
    orchestrator._bake(ctx)
    assert np.array_equal(baked[0], before + offset if with_hair else before)
    assert np.array_equal(ctx.vertices, before)
    assert np.array_equal(ctx.mesh.vertices, before[ctx.mesh.vertex_map])


def _install_hair_texture(monkeypatch, texture_hair: Callable[..., Any]) -> None:
    module = types.ModuleType("app.pipeline.scan.hair_texture")
    module.texture_hair = texture_hair  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "app.pipeline.scan.hair_texture", module)
    pipeline = types.ModuleType("app.pipeline.scan.hair")
    pipeline.tone_colors = lambda colors, curve: colors + curve  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "app.pipeline.scan.hair", pipeline)
    _install_ear_patch(monkeypatch, lambda *a: None)


def _install_ear_patch(monkeypatch, ear_patch: Callable[..., Any]) -> None:
    module = types.ModuleType("app.pipeline.scan.ear_texture")
    module.ear_patch = ear_patch  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(("fails", "line"), [(False, True), (True, True), (False, False)])
def test_kulagin_dokusu_ve_sac_cizgisi_pisirmeye_gecer(monkeypatch, fails, line):
    """Kulağın doku kaynağı kaymış kafa ve işin fotoğraflarıyla kurulur; taramanın saç çizgisi kafa arkası dolgusuna
    verilir. Kulak kurulamazsa çizgi yine verilir ve uyarı çıkar; çizgisi olmayan katmanda dolgu tahmin eder."""
    pytest.importorskip("xatlas")
    monkeypatch.setenv("BURUN_TEXTURE_SIZE", "1024")
    get_settings.cache_clear()
    mask = SimpleNamespace(person=None)
    monkeypatch.setattr("app.pipeline.segmentation.segment", lambda *a, **k: mask)
    given: list[Any] = []
    monkeypatch.setattr(
        orchestrator,
        "bake_texture",
        lambda *a, **k: given.append((k["patch"], k["hairline"])) or SimpleNamespace(jpeg=b"j", degraded=[]),
    )
    calls: list[Any] = []

    def ear_patch(hair, head, faces, views, masks):
        calls.append((hair, head, [cam.view for cam, _ in views], masks))
        return _boom() if fails else "kulak"

    uv = lambda hair, *a: (np.zeros((len(hair.vertices), 2), np.float32), b"sac", {})
    _install_hair_texture(monkeypatch, uv)
    _install_ear_patch(monkeypatch, ear_patch)
    ctx = _context("front")
    orchestrator._placeholder_geometry(ctx)
    ctx.warnings.clear()
    offset = np.zeros_like(ctx.vertices)
    offset[5] = [0.0, 0.006, 0.003]
    ctx.hair = _hair(head_offset=offset, line_distance=np.zeros(3) if line else None)
    ctx.hair.distance_to_line = lambda points, normals: np.zeros(len(points))
    orchestrator._bake(ctx)
    [(hair, head, views, masks)] = calls
    assert hair is ctx.hair and np.array_equal(head, ctx.vertices + offset)
    assert views == ["front"] and masks == {"front": mask}
    assert given == [(None if fails else "kulak", ctx.hair.distance_to_line if line else None)]
    assert _codes(ctx) == (["TEXTURE_DEGRADED"] if fails else [])


@pytest.mark.parametrize(("fails", "readable"), [(False, True), (False, False), (True, True)])
@pytest.mark.parametrize("side_by_side", [True, False])
def test_sac_dokulu_yapilamazsa_vertex_renkli(monkeypatch, tmp_path, fails, readable, side_by_side):
    """Doku kaymış kafanın üstünde, dokunun ton eğrisi, işin fotoğrafları ve kafanın bitmiş dokusuyla yapılır. Yapılamazsa
    saydam kenar kesilir, renk fotoğraf tonuna getirilir ve uyarı verilir; ikisi de GLB'ye geçer. Ton eğrisi belli olunca
    başlar (side_by_side), kafanın dokusu bitince biter; eğri hiç bildirilmezse kafanınki bitince başlar."""
    pytest.importorskip("xatlas")
    monkeypatch.setenv("BURUN_TEXTURE_SIZE", "1024")
    get_settings.cache_clear()
    mask = SimpleNamespace(person=None)
    monkeypatch.setattr("app.pipeline.segmentation.segment", lambda *a, **k: mask)
    cv2 = pytest.importorskip("cv2")
    bgr = np.full((16, 16, 3), [40, 120, 200], np.uint8)
    jpeg = cv2.imencode(".jpg", bgr)[1].tobytes() if readable else b"j"
    started = threading.Event()

    def bake_texture(*a, on_tone, **k):
        if side_by_side:
            on_tone(np.uint8(5))
            assert started.wait(10)  # saçınki, kafanın dokusu bitmeden başladı
        assert started.is_set() == side_by_side
        return SimpleNamespace(jpeg=jpeg, degraded=[], video_tone=np.uint8(5))

    monkeypatch.setattr(orchestrator, "bake_texture", bake_texture)
    seen: list[Any] = []

    def texture_hair(hair, head, faces, size, curve, views, masks, base):
        started.set()
        seen.append((hair, head, size, curve, [cam.view for cam, _ in views], masks, base()))
        if fails:
            raise RuntimeError("sahte hata")
        return np.zeros((len(hair.vertices), 2), np.float32), b"sac", {"frames": 3}

    _install_hair_texture(monkeypatch, texture_hair)
    ctx = _context("front")
    orchestrator._placeholder_geometry(ctx)
    ctx.warnings.clear()
    offset = np.zeros_like(ctx.vertices)
    offset[5] = [0.0, 0.006, 0.003]
    hair = _hair(head_offset=offset)
    hair.alpha = np.linspace(0.0, 1.0, len(hair.vertices))
    cut = _hair(head_offset=offset)
    hair.opaque = lambda: cut
    ctx.hair = hair

    orchestrator._bake(ctx)

    ((got, head, size, curve, views, masks, base),) = seen
    assert got is hair and np.array_equal(head, ctx.vertices + offset) and (size, curve) == (1024, 5)
    assert views == ["front"] and masks == {"front": mask}
    if readable:
        texture, atlas = base
        assert texture.shape == (16, 16, 3) and np.abs(texture.astype(int) - [200, 120, 40]).max() < 6  # RGB sırası
        assert np.array_equal(atlas.vmapping, ctx.mesh.vertex_map)
    else:
        assert base is None  # kafanın dokusu çözülemezse saç yine dokulu, şerit kendi renginde
    if fails:
        assert ctx.hair is cut and (cut.colors == 45).all() and _codes(ctx) == ["TEXTURE_DEGRADED"]
    else:
        assert ctx.hair is hair and (hair.colors == 40).all() and ctx.warnings == []
    written: list[Any] = []
    monkeypatch.setattr(orchestrator.export, "write_glb", lambda p, m, j, h=None: written.append(h) or b"glb")
    monkeypatch.setattr(orchestrator.export, "write_zip", lambda *a: written.append(a[4]))
    orchestrator._stage_export(ctx, tmp_path)
    assert written[0] is written[1]
    assert (written[0].texture_jpeg, written[0].alpha is hair.alpha) == ((None, False) if fails else (b"sac", True))


def test_kafanin_dokusu_yapilamazsa_sacinki_onu_beklemez(monkeypatch):
    pytest.importorskip("xatlas")
    monkeypatch.setenv("BURUN_TEXTURE_SIZE", "1024")
    get_settings.cache_clear()
    monkeypatch.setattr("app.pipeline.segmentation.segment", lambda *a, **k: SimpleNamespace(person=None))
    ended: Future[Any] = Future()

    def texture_hair(hair, head, faces, size, curve, views, masks, base):
        try:
            base()
        except CancelledError as error:
            ended.set_result(error)
            raise

    def bake_texture(*a, on_tone, **k):
        on_tone(None)
        raise RuntimeError("doku (sahte)")

    monkeypatch.setattr(orchestrator, "bake_texture", bake_texture)
    _install_hair_texture(monkeypatch, texture_hair)
    ctx = _context("front")
    orchestrator._placeholder_geometry(ctx)
    ctx.hair = _hair()
    with pytest.raises(RuntimeError, match="sahte"):
        orchestrator._bake(ctx)
    ended.result(10)


def test_doku_girdileri_onden_hazirlanir(monkeypatch):
    """Maskeler, profil silüeti ve büyük fotoğraflar doku aşamasından önce, arka planda çıkar; aşama onları alır, bir daha
    hesaplamaz. Hata orada, eskisi gibi ele alınır; hazırlanmamış olan orada hesaplanır."""
    monkeypatch.setenv("BURUN_TEXTURE_SIZE", "4096")
    get_settings.cache_clear()
    main = threading.current_thread()
    calls: list[tuple[str, bool]] = []

    def step(name: str, result: Callable[..., Any]) -> Callable[..., Any]:
        return lambda *a, **k: calls.append((name, threading.current_thread() is main)) or result(*a, **k)

    monkeypatch.setattr("app.pipeline.segmentation.segment", step("mask", lambda *a, **k: "maske"))
    monkeypatch.setattr("app.pipeline.segmentation.person_silhouette", step("silhouette", _boom))
    big = lambda path, long_edge: SimpleNamespace(rgb=np.zeros((long_edge, len(path.name), 3), np.uint8))
    monkeypatch.setattr(orchestrator, "load_image", step("source", big))
    ctx = _context("front", "right90")
    ctx.cameras = [_camera("front"), _camera("right90"), _camera("video_7")]  # video_7'nin karesi yok
    ctx.observations = {"right90": SimpleNamespace(source="yolo_pose")}

    orchestrator._prepare_texture(ctx)
    cams = [orchestrator.Camera.from_dict(c) for c in ctx.cameras[:2]]
    sources = orchestrator._texture_sources(ctx, cams, 4096)
    assert {v: rgb.shape for v, rgb in sources.items()} == {"front": (4096, 9, 3), "right90": (4096, 11, 3)}
    segment = lambda *a, **k: "sonradan"
    assert orchestrator._prepared(ctx, "mask", "front", segment, None) == "maske"
    assert orchestrator._prepared(ctx, "mask", "front", segment, None) == "sonradan"  # bir kez kullanılır
    image, coarse = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4))
    assert orchestrator._profile_silhouette(ctx, "right90", image, coarse) is coarse  # hata: kaba maske
    assert sorted(calls) == [("mask", False)] * 2 + [("silhouette", False)] + [("source", False)] * 2
    assert orchestrator._profile_silhouette(ctx, "right90", image, coarse) is coarse
    assert calls[-1] == ("silhouette", True)


def test_orkestratorun_uyarilari_sozlesmede_var():
    """Orkestratörün ürettiği her uyarı kodu errors.py'de: FACE_NOT_FOUND ve yalnız-iş kodlarının hepsi."""
    import inspect
    import re

    from app.core.errors import JOB_ONLY_CODES, MESSAGES

    source = inspect.getsource(orchestrator)
    used = set(re.findall(r'_warn\(ctx, "([A-Z_]+)"\)', source))
    used |= set(re.findall(r'"([A-Z_]+)" if slot in OPTIONAL_SLOTS else "([A-Z_]+)"', source)[0])
    assert used - {"FACE_NOT_FOUND"} == set(JOB_ONLY_CODES)
    assert JOB_ONLY_CODES <= MESSAGES.keys()
    assert all(MESSAGES[code][0] == "warning" for code in JOB_ONLY_CODES)


# ------------------------------------------------------------------ hata kodu


def test_issue_onem_derecesi_ezilebilir():
    from app.core.errors import issue

    # sözleşmede error kalan kod: uyarı politikası değişse de test geçerli kalır
    assert issue("UNSUPPORTED_FILE").severity == "error"
    assert issue("UNSUPPORTED_FILE", severity="warning").severity == "warning"


# ------------------------------------------------------------------ Ayhan'ın modülleriyle ad sözleşmesi


def test_orkestratorun_kullandigi_adlar_gercek_modullerde_var():
    """Sahteler adları doğrulamaz: Ayhan'ın modülleri kuruluysa orkestratörün içe aktardığı her ad var olmalı."""
    import importlib

    pytest.importorskip("torch")
    try:
        importlib.import_module("app.pipeline.flame.model")
    except ImportError:
        pytest.skip("Ayhan'ın FLAME modülleri bu dalda yok")
    expected = {
        "app.pipeline.landmarks": ["detect_with_fallback", "warmup"],
        "app.pipeline.fitting": ["fit_multiview", "refine_nose"],
        "app.pipeline.flame": ["flame_pivot"],
        "app.pipeline.flame.embedding": ["flame_pivot", "load_mp_flame_embedding"],
        "app.pipeline.flame.model": ["load_flame_data", "load_flame_model"],
    }
    missing = [
        f"{module}.{name}"
        for module, names in expected.items()
        for name in names
        if not hasattr(importlib.import_module(module), name)
    ]
    assert missing == []
