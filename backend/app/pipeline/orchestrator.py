"""İş akışını yönetir: aşamaları sırayla çalıştırır, süreleri ölçer, hatada yedek yola geçer. Sahip: Eren.

Kural: Kişi 1'in modeli MUTLAKA çıkar. Her aşama kendi try/except'iyle yedeğe düşer; en kötü durumda
ön fotoğraf dokulu yer tutucu kafa yazılır. Gri mesh asla çıkmaz.

Durum: landmarks / fitting / nose_refine Ayhan'ın modülleri gelince _run_* içinde bağlanacak.
O zamana kadar akış yer tutucu kafayla uçtan uca çalışır (Arda ve Anıl gerçek API'ye karşı geliştirir).

Oturtmanın dolduracağı alanlar: ctx.vertices (5023, 3) metre, ctx.faces, ctx.topology = "FLAME2023",
ctx.cameras = [{view, K, R, t, width, height}] (OpenCV). Görünüm adı fotoğraf alanı (front, right45, …)
ya da video karesi için "video_<i>" (i = ctx.video_frames sırası). Doku tüm kameraları kullanır;
metadata.cameras yalnız fotoğraf alanlarını taşır (bindirme görünümü).
"""

import hashlib
import io
import logging
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from app.api.schemas import Issue, JobStage
from app.config import get_settings
from app.core.errors import issue
from app.core.jobs import JobStore
from app.core.timing import StageTimer
from app.pipeline import export
from app.pipeline.io import LoadedImage, UnsupportedFileError, VideoFrame, extract_video_frames, load_image
from app.pipeline.texture import bake_texture
from app.pipeline.texture.projection import Camera, project
from app.pipeline.texture.uv_raster import UVAtlas, atlas_from_uv_layout, build_atlas, read_obj_uv_layout

log = logging.getLogger(__name__)

REQUIRED_SLOTS = ("front", "right45", "left45")
OPTIONAL_SLOTS = ("right90", "left90")
FALLBACK_TEXTURE_LONG_EDGE = 1024  # son yedek: ön fotoğrafın kendisi doku olur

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
    video_frames: list[VideoFrame] = field(default_factory=list)  # kamera görünüm adı: video_<i>
    observations: dict[str, Any] = field(default_factory=dict)  # Ayhan: alan → landmarks.detect çıktısı
    fit: Any = None  # Ayhan'ın oturtma çıktısı (ham)
    # Kaynak topolojideki geometri: oturtma varsa FLAME (5023 vertex), yoksa yer tutucu elipsoit.
    vertices: np.ndarray | None = None
    faces: np.ndarray | None = None
    atlas: UVAtlas | None = None  # boşsa topolojinin önbellekteki atlası kullanılır (prepare_topology)
    mesh: export.MeshData | None = None  # GLB'ye giden (UV dikişlerinde çoğaltılmış) mesh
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
    if ctx.inputs.video is not None:  # +5 video bonusu; başarısızsa akış videosuz sürer
        try:
            ctx.video_frames = extract_video_frames(ctx.inputs.video)
            log.info("video: %d kare seçildi", len(ctx.video_frames))
        except Exception:
            log.exception("video okunamadı, videosuz devam ediliyor")


def _run_landmarks(ctx: Context) -> None:
    """TODO(Ayhan entegrasyonu): her görünümde landmarks.detect → ctx.observations[slot]."""


def _run_fitting(ctx: Context) -> None:
    """TODO(Ayhan entegrasyonu): çok açılı FLAME oturtma → ctx.fit (vertices + cameras)."""


def _run_nose_refine(ctx: Context) -> None:
    """TODO(Ayhan entegrasyonu): profil silüetiyle burun ince ayarı → ctx.fit.vertices güncellenir."""


def _stage_texture(ctx: Context) -> None:
    if ctx.vertices is None:  # oturtma yok ya da başarısız → yer tutucu geometri + ön kamera
        _placeholder_geometry(ctx)
    try:
        _bake(ctx)
    except Exception:
        log.exception("doku başarısız, yalnız ön izdüşüme geçiliyor")
        _front_projection_texture(ctx)


def _bake(ctx: Context) -> None:
    assert ctx.vertices is not None and ctx.faces is not None
    atlas = ctx.atlas if _atlas_fits(ctx.atlas, ctx) else _atlas_for(ctx.vertices, ctx.faces)
    views = [
        (Camera.from_dict(c), img) for c in ctx.cameras if (img := _view_image(ctx, c["view"])) is not None
    ]
    result = bake_texture(ctx.vertices, ctx.faces, atlas, views, get_settings().texture_size)
    normals = export.vertex_normals(ctx.vertices, ctx.faces)  # kaynak topolojide → dikişte gölge kırığı yok
    ctx.mesh = export.MeshData(
        vertices=ctx.vertices[atlas.vmapping],
        faces=atlas.faces,
        uvs=atlas.uvs,
        vertex_map=atlas.vmapping,
        normals=normals[atlas.vmapping],
    )
    ctx.texture_jpeg = result.jpeg


def _view_image(ctx: Context, view: str) -> np.ndarray | None:
    """Kamera görünüm adını görüntüye çevirir: fotoğraf alanı (front, right45, …) ya da video_<i>."""
    if view in ctx.images:
        return ctx.images[view].rgb
    suffix = view.removeprefix("video_")
    if view.startswith("video_") and suffix.isdigit() and int(suffix) < len(ctx.video_frames):
        return ctx.video_frames[int(suffix)].rgb
    return None


def _front_projection_texture(ctx: Context) -> None:
    """Son yedek: UV = ön kameradaki izdüşüm, doku = ön fotoğrafın kendisi. Gri mesh asla çıkmaz."""
    from PIL import Image

    assert ctx.vertices is not None and ctx.faces is not None
    front = ctx.images["front"]
    h, w = front.rgb.shape[:2]
    cam = next((Camera.from_dict(c) for c in ctx.cameras if c["view"] == "front"), None)
    if cam is None:
        cam = Camera.from_dict(_default_front_camera(front))
    px, _ = project(ctx.vertices, cam)
    uvs = np.clip(px / [w, h], 0, 1)
    ctx.mesh = export.MeshData(
        vertices=ctx.vertices, faces=ctx.faces, uvs=uvs, vertex_map=np.arange(len(ctx.vertices))
    )
    img = Image.fromarray(front.rgb)
    img.thumbnail((FALLBACK_TEXTURE_LONG_EDGE, FALLBACK_TEXTURE_LONG_EDGE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    ctx.texture_jpeg = buf.getvalue()


def _stage_export(ctx: Context, out_dir: Path) -> None:
    assert ctx.mesh is not None and ctx.texture_jpeg is not None
    glb = export.write_glb(out_dir / "model.glb", ctx.mesh, ctx.texture_jpeg)
    try:
        export.write_zip(out_dir / "export.zip", ctx.mesh, ctx.texture_jpeg, glb)
    except Exception:  # zip atlanabilir; GLB ve metadata her zaman yazılır
        log.exception("export.zip yazılamadı")


# ---------------------------------------------------------------- UV atlası (topoloji başına bir kez)

# Yüz dizisinin özeti → atlas. FLAME'de topoloji sabittir: atlas ve raster açılışta bir kez hazırlanır,
# her iş aynı UV'yi kullanır ve xatlas + raster süresi işe girmez. Atlas her zaman mesh'in kendi
# topolojisinden seçilir: başka topolojinin atlası FLAME vertex'lerine yanlış yüzler bağlar (bozuk GLB).
_ATLASES: dict[bytes, UVAtlas] = {}


def _topology_key(faces: np.ndarray) -> bytes:
    return hashlib.sha1(np.ascontiguousarray(faces, dtype=np.int64).tobytes()).digest()


def prepare_topology(vertices: np.ndarray, faces: np.ndarray, uv_layout_obj: Path | None = None) -> UVAtlas:
    """Sabit bir topolojinin (FLAME) atlasını kurar ve saklar. Açılışta şablon (ortalama şekil) ile çağrılır.

    uv_layout_obj verilir ve yüzleri birebir uyarsa onun UV'si kullanılır (FLAME'in kendi UV düzeni;
    lisansı assets/flame/README.md'de). Yoksa ya da uymazsa xatlas.
    """
    atlas: UVAtlas | None = None
    if uv_layout_obj is not None:
        try:
            obj_faces, uv_coords, uv_faces = read_obj_uv_layout(uv_layout_obj)
            if np.array_equal(obj_faces, faces):
                atlas = atlas_from_uv_layout(obj_faces, uv_coords, uv_faces)
            else:
                log.warning("UV OBJ'sinin yüzleri topolojiyle uyuşmuyor; xatlas kullanılıyor")
        except (OSError, ValueError):
            log.exception("UV OBJ'si okunamadı; xatlas kullanılıyor")
    if atlas is None:
        atlas = build_atlas(vertices, faces)
    _ATLASES[_topology_key(faces)] = atlas
    return atlas


def _atlas_for(vertices: np.ndarray, faces: np.ndarray) -> UVAtlas:
    """Bu topolojinin atlası; açılışta hazırlanmadıysa şimdi kurulur (yalnız ilk iş yavaşlar)."""
    atlas = _ATLASES.get(_topology_key(faces))
    if atlas is None:
        t0 = time.perf_counter()
        atlas = prepare_topology(vertices, faces)
        log.info("atlas iş sırasında kuruldu (%d vertex, %.2f sn)", len(vertices), time.perf_counter() - t0)
    return atlas


def _atlas_fits(atlas: UVAtlas | None, ctx: Context) -> bool:
    """ctx.atlas gerçekten bu mesh'in mi? (yüz sayısı ve vertex aralığı)"""
    assert ctx.vertices is not None and ctx.faces is not None
    return (
        atlas is not None
        and len(atlas.faces) == len(ctx.faces)
        and int(atlas.vmapping.max()) < len(ctx.vertices)
    )


# ---------------------------------------------------------------- yer tutucu (son yedek)


@lru_cache
def _ellipsoid_head(n_lat: int = 48, n_lon: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Baş boyutlarında elipsoit + küçük burun tümseği (yer tutucu; FLAME gelene kadar)."""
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
    verts = (verts + export.vertex_normals(verts, faces) * bump[:, None]).astype(np.float32)
    verts.setflags(write=False)  # lru_cache ile paylaşılıyor: yerinde değiştirilemesin
    faces.setflags(write=False)
    return verts, faces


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


def _placeholder_atlas() -> UVAtlas:
    return _atlas_for(*_ellipsoid_head())


def _default_front_camera(front: LoadedImage) -> dict[str, Any]:
    """Oturtma yokken ön kamera tahmini: baş ~0,5 m uzakta, görüntü merkezinde."""
    h, w = front.rgb.shape[:2]
    f = front.focal_35mm * max(w, h) / 36.0 if front.focal_35mm else 1.2 * max(w, h)
    return {
        "view": "front",
        "K": [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]],
        "R": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        "t": [0, 0, 0.5],
        "width": w,
        "height": h,
    }


def _placeholder_geometry(ctx: Context) -> None:
    verts, faces = _ellipsoid_head()
    ctx.vertices, ctx.faces, ctx.atlas = verts, faces, None
    ctx.topology = "PLACEHOLDER"
    ctx.cameras = [_default_front_camera(ctx.images["front"])]
    tip = verts[int(np.argmax(verts[:, 2]))]
    ctx.pivot = {
        "nasion": [0.0, 0.035, float(tip[2]) - 0.012],
        "pronasale": [round(float(c), 5) for c in tip],
        "subnasale": [0.0, -0.035, float(tip[2]) - 0.015],
    }


# ---------------------------------------------------------------- iş döngüsü


def warmup() -> None:
    """Açılışta ağır içe aktarmalar ve UV raster (süre ölçümüne girmez). Hata akışı durdurmaz."""
    t0 = time.perf_counter()
    try:
        import cv2  # noqa: F401
        import open3d  # noqa: F401

        _placeholder_atlas().raster(get_settings().texture_size)
        # TODO(Eren, CP1): FLAME şablonu gelince
        #   prepare_topology(şablon_vertex, flame_faces[, assets/flame/<UV'li şablon>.obj]).raster(boyut)
        # TODO(Ayhan): MediaPipe ve torch ısınması
    except Exception:
        log.exception("ısınma tamamlanamadı (pipeline bağımlılıkları kurulu mu? make setup-pipeline)")
        return
    log.info("ısınma bitti: %.2f sn", time.perf_counter() - t0)


def _metadata(ctx: Context, timings: dict[str, float]) -> dict[str, Any]:
    assert ctx.mesh is not None
    return {
        "schema_version": "1.0",
        "units": "m",
        "frame": {"up": "+Y", "forward": "+Z", "left": "+X"},
        "topology": ctx.topology,
        "flame_vertex_count": int(ctx.mesh.vertex_map.max()) + 1,
        "vertex_map": ctx.mesh.vertex_map.astype(int).tolist(),
        "cameras": [c for c in ctx.cameras if c["view"] in REQUIRED_SLOTS + OPTIONAL_SLOTS],
        "pivot": ctx.pivot,
        "inputs_used": {
            **{slot: slot in ctx.images for slot in REQUIRED_SLOTS + OPTIONAL_SLOTS},
            # kamerası olan (oturtmaya ve dokuya giren) video kareleri; arayüzdeki "Video: N kare" rozeti
            "video_frames": sum(c["view"].startswith("video_") for c in ctx.cameras),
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
