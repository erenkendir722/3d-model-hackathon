"""İş akışını yönetir: aşamaları sırayla çalıştırır, süreleri ölçer, hatada yedek yola geçer. Sahip: Eren.

Kural: Kişi 1'in modeli MUTLAKA çıkar. Her aşama kendi try/except'iyle yedeğe düşer; en kötü durumda
ön fotoğraf dokulu yer tutucu kafa yazılır. Gri mesh asla çıkmaz.

Durum (iskelet): landmarks / fitting / nose_refine Ayhan'ın modülleri gelince _run_* içinde bağlanacak.
O zamana kadar akış yer tutucu kafayla uçtan uca çalışır (Arda ve Anıl gerçek API'ye karşı geliştirir).
"""

import io
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.api.schemas import Issue, JobStage
from app.config import get_settings
from app.core.errors import issue
from app.core.jobs import JobStore
from app.core.timing import StageTimer
from app.pipeline import export
from app.pipeline.io import LoadedImage, UnsupportedFileError, load_image

log = logging.getLogger(__name__)

REQUIRED_SLOTS = ("front", "right45", "left45")
OPTIONAL_SLOTS = ("right90", "left90")
TEXTURE_LONG_EDGE = 1024  # yer tutucu doku; gerçek doku settings.texture_size

# Aşama bittiğinde ulaşılan ilerleme (bütçe oranlarına yakın: docs/architecture.md).
PROGRESS: dict[str, float] = {
    "io": 0.08,
    "landmarks": 0.2,
    "fitting": 0.45,
    "nose_refine": 0.6,
    "texture": 0.85,
    "export": 0.97,
}


class JobFailed(Exception):
    def __init__(self, problem: Issue) -> None:
        super().__init__(problem.code)
        self.issue = problem


@dataclass
class JobInputs:
    photos: dict[str, Path]  # alan → dosya yolu
    video: Path | None = None


@dataclass
class Context:
    """Aşamalar arasında taşınan durum."""

    inputs: JobInputs
    images: dict[str, LoadedImage] = field(default_factory=dict)
    video_frames: list[np.ndarray] = field(default_factory=list)
    observations: dict[str, Any] = field(default_factory=dict)  # Ayhan: alan → landmarks.detect çıktısı
    fit: Any = None  # Ayhan: vertices (5023, 3) metre + cameras (OpenCV)
    mesh: export.MeshData | None = None
    texture_jpeg: bytes | None = None
    topology: str = "PLACEHOLDER"
    cameras: list[dict[str, Any]] = field(default_factory=list)
    pivot: dict[str, list[float]] = field(default_factory=dict)
    warnings: list[Issue] = field(default_factory=list)


# ---------------------------------------------------------------- aşamalar


def _stage_io(ctx: Context) -> None:
    for slot, path in ctx.inputs.photos.items():
        try:
            ctx.images[slot] = load_image(path)
        except UnsupportedFileError:
            if slot in REQUIRED_SLOTS:
                raise JobFailed(issue("UNSUPPORTED_FILE")) from None
            log.warning("isteğe bağlı fotoğraf okunamadı, atlanıyor: %s", slot)
    # TODO(Eren): ctx.video_frames = io.extract_video_frames(ctx.inputs.video) (+5 video bonusu)


def _run_landmarks(ctx: Context) -> None:
    """TODO(Ayhan entegrasyonu): her görünümde landmarks.detect → ctx.observations[slot]."""


def _run_fitting(ctx: Context) -> None:
    """TODO(Ayhan entegrasyonu): çok açılı FLAME oturtma → ctx.fit (vertices + cameras)."""


def _run_nose_refine(ctx: Context) -> None:
    """TODO(Ayhan entegrasyonu): profil silüetiyle burun ince ayarı → ctx.fit.vertices güncellenir."""


def _stage_texture(ctx: Context) -> None:
    if ctx.fit is None:
        _placeholder_head(ctx)
        return
    # TODO(Eren): doku v0/v1 (texture/) — FLAME UV + çok görünümlü izdüşüm.
    _placeholder_head(ctx)


def _stage_export(ctx: Context, out_dir: Path) -> None:
    assert ctx.mesh is not None and ctx.texture_jpeg is not None
    glb = export.write_glb(out_dir / "model.glb", ctx.mesh, ctx.texture_jpeg)
    try:
        export.write_zip(out_dir / "export.zip", ctx.mesh, ctx.texture_jpeg, glb)
    except Exception:  # zip atlanabilir; GLB ve metadata her zaman yazılır
        log.exception("export.zip yazılamadı")


# ---------------------------------------------------------------- yer tutucu (son yedek)


def _ellipsoid_head(n_lat: int = 48, n_lon: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Baş boyutlarında elipsoit + küçük burun tümseği; UV dikişi yok (vertex çoğalmaz)."""
    rx, ry, rz = 0.075, 0.11, 0.095
    lat = np.linspace(0, np.pi, n_lat + 1)[1:-1]  # kutuplar ayrı
    lon = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    ring = np.stack([np.sin(la) * np.sin(lo), np.cos(la), np.sin(la) * np.cos(lo)], axis=-1).reshape(-1, 3)
    unit = np.vstack([[0, 1, 0], ring, [0, -1, 0]])
    verts = unit * [rx, ry, rz]
    faces = _ellipsoid_faces(n_lat, n_lon)
    # burun: ön orta hatta, normal yönünde Gauss tümseği (en çok ~2 cm)
    bump = 0.02 * np.exp(-((verts[:, 0] / 0.012) ** 2 + ((verts[:, 1] + 0.005) / 0.028) ** 2))
    bump[verts[:, 2] <= 0] = 0
    verts = verts + export.vertex_normals(verts, faces) * bump[:, None]
    return verts.astype(np.float32), faces


def _ellipsoid_faces(n_lat: int, n_lon: int) -> np.ndarray:
    rings = n_lat - 1
    south = 1 + rings * n_lon
    faces: list[tuple[int, int, int]] = []
    for j in range(n_lon):
        j2 = (j + 1) % n_lon
        faces.append((0, 1 + j, 1 + j2))
        for i in range(rings - 1):
            a, b = 1 + i * n_lon + j, 1 + i * n_lon + j2
            c, d = a + n_lon, b + n_lon
            faces += [(a, d, b), (a, c, d)]
        last = 1 + (rings - 1) * n_lon
        faces.append((south, last + j2, last + j))
    return np.asarray(faces, dtype=np.int64)


def _placeholder_head(ctx: Context) -> None:
    from PIL import Image

    front = ctx.images["front"]
    verts, faces = _ellipsoid_head()
    rx, ry = float(np.abs(verts[:, 0]).max()), float(np.abs(verts[:, 1]).max())
    # Ön fotoğraftan düzlemsel izdüşüm: +X (kişinin solu) görüntünün sağına düşer.
    u = 0.5 + 0.25 * verts[:, 0] / rx
    v = 0.5 - 0.3 * verts[:, 1] / ry
    ctx.mesh = export.MeshData(
        vertices=verts,
        faces=faces,
        uvs=np.stack([u, v], axis=1),
        vertex_map=np.arange(len(verts)),
    )
    img = Image.fromarray(front.rgb)
    img.thumbnail((TEXTURE_LONG_EDGE, TEXTURE_LONG_EDGE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    ctx.texture_jpeg = buf.getvalue()
    ctx.topology = "PLACEHOLDER"

    h, w = front.rgb.shape[:2]
    f = front.focal_35mm * max(w, h) / 36.0 if front.focal_35mm else 1.2 * max(w, h)
    ctx.cameras = [
        {
            "view": "front",
            "K": [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]],
            "R": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
            "t": [0, 0, 0.5],
            "width": w,
            "height": h,
        }
    ]
    tip = verts[int(np.argmax(verts[:, 2]))]
    ctx.pivot = {
        "nasion": [0.0, 0.035, float(tip[2]) - 0.012],
        "pronasale": [round(float(c), 5) for c in tip],
        "subnasale": [0.0, -0.035, float(tip[2]) - 0.015],
    }


# ---------------------------------------------------------------- iş döngüsü


def _metadata(ctx: Context, timings: dict[str, float]) -> dict[str, Any]:
    assert ctx.mesh is not None
    return {
        "schema_version": "1.0",
        "units": "m",
        "frame": {"up": "+Y", "forward": "+Z", "left": "+X"},
        "topology": ctx.topology,
        "flame_vertex_count": int(ctx.mesh.vertex_map.max()) + 1,
        "vertex_map": ctx.mesh.vertex_map.astype(int).tolist(),
        "cameras": ctx.cameras,
        "pivot": ctx.pivot,
        "inputs_used": {
            **{slot: slot in ctx.images for slot in REQUIRED_SLOTS + OPTIONAL_SLOTS},
            "video_frames": len(ctx.video_frames),
        },
        "timings": timings,
        "warnings": [w.model_dump() for w in ctx.warnings],
    }


def run_job(store: JobStore, job_id: str, inputs: JobInputs) -> None:
    timer = StageTimer()
    ctx = Context(inputs=inputs)
    out_dir = store.outputs_dir(job_id)
    delay = get_settings().mock_stage_delay_s
    stages: list[tuple[JobStage, Any]] = [
        ("io", _stage_io),
        ("landmarks", _run_landmarks),
        ("fitting", _run_fitting),
        ("nose_refine", _run_nose_refine),
        ("texture", _stage_texture),
        ("export", lambda c: _stage_export(c, out_dir)),
    ]
    store.update(job_id, status="running")
    previous = 0.0
    try:
        for name, fn in stages:
            store.update(
                job_id, stage=name, progress=previous, elapsed_s=timer.elapsed, timings=dict(timer.timings)
            )
            with timer.stage(name):
                if delay:
                    time.sleep(delay)  # yalnız arayüz geliştirme (BURUN_MOCK_STAGE_DELAY_S)
                fn(ctx)
            previous = PROGRESS[name]
        timings = {**timer.timings, "total": timer.elapsed}
        export.write_metadata(out_dir / "metadata.json", _metadata(ctx, timings))
        store.update(
            job_id,
            status="done",
            stage="done",
            progress=1.0,
            elapsed_s=timer.elapsed,
            timings=timings,
            warnings=ctx.warnings,
        )
        log.info("iş %s bitti: %.2f sn %s", job_id, timer.elapsed, timings)
    except JobFailed as exc:
        store.update(
            job_id,
            status="error",
            error=exc.issue,
            elapsed_s=timer.elapsed,
            timings=dict(timer.timings),
            warnings=ctx.warnings,
        )
    except Exception:
        log.exception("iş %s beklenmedik hata", job_id)
        # TODO(Eren): genel hata kodu (PIPELINE_FAILED) sözleşmeye eklenecek: errors.py + api.md + tr.ts.
        problem = Issue(
            code="PIPELINE_FAILED",
            severity="error",
            message="Model üretilirken beklenmedik bir hata oluştu. Lütfen tekrar deneyin.",
        )
        store.update(
            job_id,
            status="error",
            error=problem,
            elapsed_s=timer.elapsed,
            timings=dict(timer.timings),
            warnings=ctx.warnings,
        )
