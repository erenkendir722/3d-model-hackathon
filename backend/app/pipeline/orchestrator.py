"""İş akışını yönetir: aşamaları sırayla çalıştırır, süreleri ölçer, hatada yedek yola geçer. Sahip: Eren.

Kural: Kişi 1'in modeli MUTLAKA çıkar. Her aşama kendi try/except'iyle yedeğe düşer; en kötü durumda
ön fotoğraf dokulu yer tutucu kafa yazılır. Gri mesh asla çıkmaz.

Yedek zinciri (her yedek yol işe bir uyarı ekler: hiçbiri sessiz kalmaz, core/errors.py JOB_ONLY_CODES):
    io           isteğe bağlı profil okunamazsa atlanır (PROFILE_DROPPED); video okunamazsa videosuz
                 sürer (VIDEO_NOT_USED)
    landmarks    başarısızsa oturtma noktaları kendisi arar; ön fotoğrafta yüz yoksa FACE_NOT_FOUND uyarısı döner
    fitting      başarısızsa, sonucu akla yatkın değilse, kapalıysa (BURUN_ENABLE_FITTING=false) ya da
                 modül veya FLAME dosyası yoksa → yer tutucu kafa (PLACEHOLDER_HEAD). Hiçbir görünümde yüz
                 oturtulamazsa ortalama FLAME (AVERAGE_FACE). Yüzü bulunamayan çapraz ya da profil görünümü
                 dokudan ve bindirmeden çıkar (OBLIQUE_DROPPED, PROFILE_DROPPED). Videonun hazır taraması
                 varsa (`make scan`) saç katmanı da burada kurulur; çıkmazsa model saçsız (HAIR_NOT_USED)
    nose_refine  başarısızsa, emniyet denetiminden geçemezse ya da profil kontur hatasını büyütürse →
                 oturtmanın burnu kalır (NOSE_REFINE_REJECTED); silüeti kullanılamayan profil
                 (PROFILE_MISALIGNED)
    texture      kişi maskesi yoksa maskesiz (SEGMENTATION_MISSING); iç adımlardan biri atlanırsa
                 (TEXTURE_DEGRADED); başarısızsa → ön fotoğraf izdüşümü (TEXTURE_FALLBACK)
Ayhan'ın modülleri (landmarks, fitting, flame) fonksiyon içinde içe aktarılır: temel kurulumda ve FLAME
dosyası yokken akış yer tutucu kafayla uçtan uca çalışır.

Oturtmanın dolduracağı alanlar: ctx.vertices (5023, 3) metre, ctx.faces, ctx.topology = "FLAME2023",
ctx.cameras = [{view, K, R, t, width, height}] (OpenCV). Görünüm adı fotoğraf alanı (front, right45, …)
ya da video karesi için "video_<i>" (i = ctx.video_frames sırası). Doku tüm kameraları kullanır;
metadata.cameras yalnız fotoğraf alanlarını taşır (bindirme görünümü).
"""

import copy
import hashlib
import io
import logging
import math
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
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
from app.pipeline.io import (
    LONG_EDGE,
    LoadedImage,
    UnsupportedFileError,
    VideoFrame,
    extract_video_frames,
    load_image,
)
from app.pipeline.parallel import in_background
from app.pipeline.texture import bake_texture
from app.pipeline.texture.projection import Camera, project
from app.pipeline.texture.uv_raster import UVAtlas, atlas_from_uv_layout, build_atlas, read_obj_uv_layout

log = logging.getLogger(__name__)

REQUIRED_SLOTS = ("front", "right45", "left45")
OPTIONAL_SLOTS = ("right90", "left90")
FALLBACK_TEXTURE_LONG_EDGE = 1024  # son yedek: ön fotoğrafın kendisi doku olur
PIVOT_KEYS = ("nasion", "pronasale", "subnasale")  # metadata.pivot (docs/api.md)
# Oturtma sonucunun akla yatkınlık sınırı: kafanın en uzun ekseni (m). Dışındaysa sonuç bozuk sayılır.
FIT_EXTENT_RANGE_M = (0.10, 0.45)
# Burun ince ayarı profil kontur hatasını bundan fazla büyütürse oturtmanın burnu kalır (mm).
REFINE_MAX_WORSENING_MM = 0.5
# Doku kaynağının uzun kenarı en çok atlas kenarının bu katıdır (_texture_sources): 4096'lık atlasta 4096 px.
# 12 MP'lik telefon fotoğrafı (4032 px) küçültülmeden okunur; 24/48 MP'lik fotoğraf bellek için 4096'ya iner.
TEXTURE_SOURCE_PX_PER_TEXEL = 1.0

IO_THREADS = 8  # fotoğraflar ve videonun özeti yan yana okunur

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
    scan: "Future[Path | None] | None" = None  # işin hazır taraması; bir kez aranır (_job_scan)
    # Dokunun arka planda hazırlanan girdileri (_prepare_texture): (tür, görünüm) → iş
    prepared: "dict[tuple[str, str], Future[Any]]" = field(default_factory=dict)
    observations: dict[str, Any] = field(default_factory=dict)  # alan → landmarks.detect_with_fallback çıktısı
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
    hair: Any = None  # scan/hair.HairMesh (Faz 2.8): GLB'nin `hair` düğümü; yoksa None


# ---------------------------------------------------------------- aşamalar


def _stage_io(ctx: Context) -> None:
    with ThreadPoolExecutor(IO_THREADS) as pool:
        ctx.scan = pool.submit(_find_job_scan, ctx.inputs.video)  # videonun özeti fotoğraflar okunurken çıkar
        loads = {slot: pool.submit(load_image, path) for slot, path in ctx.inputs.photos.items()}
        for slot, load in loads.items():
            try:
                ctx.images[slot] = load.result()
            except UnsupportedFileError:
                if slot in REQUIRED_SLOTS:
                    raise JobFailed(issue("UNSUPPORTED_FILE")) from None
                log.warning("isteğe bağlı fotoğraf okunamadı, atlanıyor: %s", slot)
                _warn(ctx, "PROFILE_DROPPED")  # isteğe bağlı alanlar yalnız ±90° profiller
    if ctx.inputs.video is not None:  # +5 video bonusu; başarısızsa akış videosuz sürer
        try:
            ctx.video_frames = _video_frames(ctx, ctx.inputs.video)
            log.info("video: %d kare seçildi", len(ctx.video_frames))
        except Exception:
            log.exception("video okunamadı, videosuz devam ediliyor")
            _warn(ctx, "VIDEO_NOT_USED")


def _video_frames(ctx: Context, video: Path) -> list[VideoFrame]:
    """Videodan seçilen kareler. Videonun kendi taraması varsa oradaki kopyadan (scan/cache.py): her modelde aynı
    çıkarlar, video yeniden çözülmez."""
    settings = get_settings()
    limits = {"max_frames": max(1, settings.video_max_frames), "deadline_s": max(1.0, settings.video_deadline_s)}
    if settings.scan_dir is None:  # BURUN_SCAN_DIR başka bir videonun taraması olabilir
        try:
            work = _job_scan(ctx)
            if work is not None:
                from app.pipeline.scan import cache

                return cache.video_frames(work, video, **limits)
        except Exception:
            log.exception("taramadaki kareler kullanılamadı; video çözülüyor")
    return extract_video_frames(video, **limits)


def _warn(ctx: Context, code: str) -> None:
    """İş sırasında bulunan sorun üretimi durdurmaz: uyarı olarak bir kez eklenir."""
    if all(w.code != code for w in ctx.warnings):
        ctx.warnings.append(issue(code, severity="warning"))


def _run_landmarks(ctx: Context) -> None:
    """Her fotoğrafta yüz noktaları (Ayhan: landmarks.detect_with_fallback) → ctx.observations[slot].

    MediaPipe profilde yüz bulamazsa YOLO-pose'un 18 noktası gelir (yalnız ±90° alanlarında). Hata alan ya da
    yüz bulunmayan görünüm None olur; oturtma None profilde yalnız YOLO-pose'u yeniden dener. Ön fotoğrafta
    yüz yoksa üretim sürer (yedek yol), FACE_NOT_FOUND uyarısı döner.
    """
    if not get_settings().enable_fitting:
        return
    try:
        from app.pipeline.landmarks import detect_with_fallback
    except ImportError:
        log.warning("landmarks modülü yok (make setup-pipeline?); oturtma atlanacak")
        return
    for slot, img in ctx.images.items():
        try:
            observation = detect_with_fallback(img.rgb, slot)
        except Exception:
            log.exception("yüz noktaları çıkarılamadı: %s", slot)
            ctx.observations[slot] = None  # gözlemsiz: kamerası tahmini sayılır (_observed_cameras)
            continue
        ctx.observations[slot] = observation
        if observation is None and slot == "front":
            _warn(ctx, "FACE_NOT_FOUND")


def _run_fitting(ctx: Context) -> None:
    """Çok açılı FLAME oturtma (Ayhan: fit_multiview). Başarısızsa ctx.vertices boş kalır → yer tutucu kafa."""
    if not get_settings().enable_fitting:
        return
    try:
        from app.pipeline.fitting import fit_multiview

        fit = fit_multiview(ctx.images, ctx.observations, ctx.video_frames)
        _check_geometry(fit.vertices, fit.faces)
    except (ImportError, FileNotFoundError) as exc:  # kurulum eksik: her işte uzun hata izi basılmasın
        log.warning("FLAME oturtma kullanılamıyor (%s); yer tutucu kafaya geçiliyor", exc)
        return
    except Exception:
        log.exception("FLAME oturtma başarısız; yer tutucu kafaya geçiliyor")
        return
    fit = _with_eyelids(ctx, fit)
    ctx.fit = fit
    ctx.vertices, ctx.faces = fit.vertices, fit.faces
    ctx.topology = "FLAME2023"
    ctx.cameras = _with_video_cameras(_observed_cameras(ctx, fit.cameras), fit.all_cameras)
    ctx.pivot = _valid_pivot(fit.pivot)
    if getattr(fit, "used_template", False):
        _warn(ctx, "AVERAGE_FACE")  # görünümlerin düşmesi bunun içinde: ayrıca uyarılmaz
    else:
        _warn_dropped_views(ctx, fit)
    log.info(
        "oturtma: %d kamera (%d video), yeniden izdüşüm hatası %.2f px",
        len(ctx.cameras),
        fit.video_views_used,
        fit.reproj_error_px,
    )
    ctx.hair = _scan_hair(ctx, fit)


def _with_eyelids(ctx: Context, fit: Any) -> Any:
    """Kapak açıklığı fotoğraflara uydurulur (Faz 1.1, fitting/eyelids.py). Sonraki aşamalar (burun ince ayarı,
    doku) bu kapaklarla çalışır. Başarısızsa ya da uygun görünüm yoksa oturtmanın kapakları kalır."""
    if not get_settings().enable_eyelid_fit:
        return fit
    try:
        from app.pipeline.fitting import fit_eyelids
        from app.pipeline.flame import flame_pivot
    except ImportError:  # oturtma modülü eksik: kapaklar oturtmadaki gibi kalır
        return fit
    try:
        result = fit_eyelids(fit, ctx.observations)
        if result is None:
            return fit
        _check_geometry(result.vertices, fit.faces)
        pivot = flame_pivot(result.vertices)
    except Exception:
        log.exception("kapak oturtması başarısız; oturtmanın kapakları kalıyor")
        return fit
    log.info(
        "kapaklar (mm; üst iner, alt çıkar): %s · göz bölgesi (x mm, y mm, dönme °): %s · %d görünüm · "
        "kapak noktası hatası %.2f → %.2f mm · küreden itilen vertex %d",
        {eye: tuple(round(a, 2) for a in amount) for eye, amount in result.amounts_mm.items()},
        {eye: tuple(round(a, 2) for a in shift) for eye, shift in getattr(result, "shifts", {}).items()},
        len(result.views),
        result.residual_before_mm,
        result.residual_after_mm,
        result.pushed_vertices,
    )
    updated = copy.copy(fit)
    updated.vertices, updated.pivot = result.vertices, pivot
    return updated


def _job_scan(ctx: Context) -> Path | None:
    """Bu işin hazır taraması; ilk çağrıda aranır. Aranırken hata çıktıysa her çağrı aynı hatayı verir."""
    if ctx.scan is None:
        ctx.scan = in_background(_find_job_scan, ctx.inputs.video)
    return ctx.scan.result()


def _find_job_scan(video: Path | None) -> Path | None:
    """Yüklenen videonun kendi taraması (`make scan`), yoksa None. BURUN_SCAN_DIR verildiyse videoya bakılmadan o."""
    settings = get_settings()
    if settings.scan_dir is not None:
        return Path(settings.scan_dir)
    if video is None:
        return None
    from app.pipeline.scan.run import find_scan

    work = find_scan(video, settings.scan_root)
    log.info("bu videonun hazır taraması %s", "bulundu" if work else "yok; model saçsız (make scan)")
    return work


def _scan_hair(ctx: Context, fit: Any) -> Any:
    """İşin hazır taraması varsa (_job_scan, Faz 2.8) taramanın saçı, oturtmanın kafa derisinin üstünde düzgün bir katman
    olarak (scan/hair.py). ctx.vertices değişmez: başın arkasının ve kulakların kayması (hair.head_offset) doku
    pişerken ve dışa aktarımda uygulanır (_bake, _head_under_hair). Çıkarılamazsa model saçsız, kafa aynen kalır
    (HAIR_NOT_USED)."""
    try:
        work = _job_scan(ctx)
        if work is None:
            return None
        if getattr(fit, "used_template", False):
            raise ValueError("oturtma ortalama yüz: tarama kişiye hizalanamaz")
        from app.pipeline.scan.hair import scan_hair

        _prepare_texture(ctx)
        hair = scan_hair(work, fit.vertices, fit.faces)
        if len(hair.faces) == 0 or not np.isfinite(hair.vertices).all():
            raise ValueError("saç mesh'i boş ya da sayısal değil")
        offset = hair.head_offset
        if offset is not None and (offset.shape != np.shape(fit.vertices) or not np.isfinite(offset).all()):
            raise ValueError("kafanın kayması oturtmayla uyuşmuyor ya da sayısal değil")
    except Exception:
        log.exception("taramadan saç çıkarılamadı; model saçsız")
        _warn(ctx, "HAIR_NOT_USED")
        return None
    info = hair.info
    log.info(
        "saç katmanı: %d vertex · hiza artığı %s mm · veri payı %s (güvenli %s), gözlenen saçın kafa derisi içindeki "
        "payı %s · kalınlık p10/p50/p90 %s mm · kafa derisine en yakın %s mm · başın arkası en çok %s mm içeri, "
        "kulaklar (sol, sağ) %s mm kaydı (yeri taramadan: %s) · %s sn",
        len(hair.vertices),
        info.get("align_residual_mm"),
        info.get("data_share"),
        info.get("confident_share"),
        info.get("observed_inside_share"),
        info.get("thickness_mm"),
        info.get("min_clearance_mm"),
        info.get("tuck_max_mm"),
        info.get("ear_shift_mm"),
        info.get("ear_from_scan"),
        info.get("seconds_total"),
    )
    return hair


def _warn_dropped_views(ctx: Context, fit: Any) -> None:
    """Yüklenen ama yüz noktası bulunamayan ya da okunamayan çapraz/profil fotoğrafı (ön: FACE_NOT_FOUND).

    Böyle bir görünümün kamerası varsayımdır (fit.estimated_views) ya da gözlemsizdir: dokudan ve bindirmeden
    çıkar (_observed_cameras). Profilde en sık neden YOLO-pose'un kurulu olmamasıdır (make doctor).
    """
    estimated = set(getattr(fit, "estimated_views", None) or ())
    for slot in ctx.inputs.photos:
        if slot == "front":
            continue
        unreadable = slot not in ctx.images
        no_face = slot in estimated or (slot in ctx.observations and ctx.observations[slot] is None)
        if unreadable or no_face:
            log.warning("görünüm modele katılmadı: %s (%s)", slot, "okunamadı" if unreadable else "yüz yok")
            _warn(ctx, "PROFILE_DROPPED" if slot in OPTIONAL_SLOTS else "OBLIQUE_DROPPED")


def _run_nose_refine(ctx: Context) -> None:
    """Profil silüeti ve burun noktalarıyla ince ayar (Ayhan: refine_nose). Pivot son burundan tazelenir.

    Başarısızsa, refine_nose'un emniyet denetiminden geçemezse ya da profil kontur hatasını büyütürse
    oturtmanın burnu kalır (NOSE_REFINE_REJECTED). Silüeti kullanılamayan profil: PROFILE_MISALIGNED.
    """
    if ctx.fit is None or ctx.vertices is None or not get_settings().enable_nose_refine:
        return
    try:
        from app.pipeline.fitting import refine_nose
        from app.pipeline.flame import flame_pivot

        # Bütün fotoğraflar gider: YOLO-pose ya da gözlemsiz profilin kamerasını ince ayar burunsuz ön kontura
        # dönme + ölçek + ötelemeyle hizalar (register_profile), hiza tutmazsa o silüeti kullanmaz
        # (PROFILE_MISALIGNED). Doku yine yalnız gözlemli kameraları alır (_observed_cameras).
        refined = refine_nose(ctx.fit, ctx.images, ctx.observations)
        _warn_unused_profiles(ctx, getattr(refined, "profiles_used", None))
        if np.shape(refined.vertices) != np.shape(ctx.vertices):
            raise ValueError(f"ince ayar vertex sayısını değiştirdi: {np.shape(refined.vertices)}")
        _check_geometry(refined.vertices, ctx.faces)
        before, after = refined.contour_error_before_mm, refined.contour_error_after_mm
        if before is not None and after is not None and after > before + REFINE_MAX_WORSENING_MM:
            log.warning(
                "ince ayar profil hatasını büyüttü (%.2f → %.2f mm); oturtmanın burnu kalıyor", before, after
            )
            _warn(ctx, "NOSE_REFINE_REJECTED")
            return
        pivot = _valid_pivot(flame_pivot(refined.vertices))
    except Exception:
        log.exception("burun ince ayarı başarısız; oturtmanın burnu kalıyor")
        _warn(ctx, "NOSE_REFINE_REJECTED")
        return
    if getattr(refined, "accepted", True) is False:  # refine_nose oturtma vertex'lerini döndürdü
        _warn(ctx, "NOSE_REFINE_REJECTED")
    ctx.vertices = refined.vertices
    ctx.cameras = _with_video_cameras(_observed_cameras(ctx, refined.cameras), ctx.fit.all_cameras)
    if pivot:
        ctx.pivot = pivot


def _warn_unused_profiles(ctx: Context, used: Any) -> None:
    """Yüklenen bir ±90° profilin silüeti ince ayarda kullanılmadıysa (hiza tutmadı, silüet çıkmadı) uyarır.

    `used` refine_nose'un profiles_used alanıdır; yoksa (eski sonuç ya da sahte) denetim atlanır.
    """
    if used is None:
        return
    unused = [s for s in OPTIONAL_SLOTS if s in ctx.images and s not in used]
    if unused:
        log.warning("profil silüeti ince ayarda kullanılamadı: %s", unused)
        _warn(ctx, "PROFILE_MISALIGNED")


def _check_geometry(vertices: np.ndarray, faces: np.ndarray) -> None:
    """Oturtma çıktısı akla yatkın mı? Değilse ValueError: çağıran yedeğe düşer, bozuk GLB çıkmaz."""
    v, f = np.asarray(vertices), np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or len(f) == 0:
        raise ValueError(f"beklenmeyen biçim: vertices {v.shape}, faces {f.shape}")
    if not np.isfinite(v).all():
        raise ValueError("vertex'lerde NaN ya da sonsuz değer var")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError("yüz indeksleri vertex aralığının dışında")
    extent = float((v.max(axis=0) - v.min(axis=0)).max())
    lo, hi = FIT_EXTENT_RANGE_M
    if not lo <= extent <= hi:
        raise ValueError(f"kafa boyutu akla yatkın değil: {extent:.3f} m")


def _observed_cameras(ctx: Context, cameras: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Yalnız yüz noktaları bulunan fotoğrafların kameraları.

    MediaPipe ve YOLO-pose ikisi de yüz bulamazsa oturtma o kamerayı varsayımla kurar (uzaklık, ortalama, tam 90°);
    izdüşüm onlarca piksel kayar ve n·v ağırlığı yüzünden burnun yan duvarında dokuya baskın çıkar.
    Bu kameralar doku ve bindirmeden çıkarılır. Hiç gözlem yoksa (beklenmez) liste olduğu gibi kalır.
    """
    kept = [c for c in cameras if ctx.observations.get(c["view"]) is not None]
    if not kept:
        return list(cameras)
    dropped = [c["view"] for c in cameras if c not in kept]
    if dropped:
        log.info("tahmini kameralar doku ve bindirmeden çıkarıldı: %s", dropped)
    return kept


def _with_video_cameras(
    photo_cameras: list[dict[str, Any]], all_cameras: dict[str, dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Fotoğraf kameraları + video kameraları (video_<i>). Doku hepsini, metadata yalnız fotoğrafları kullanır."""
    cameras = [dict(c) for c in photo_cameras]
    seen = {c["view"] for c in cameras}
    for cam in (all_cameras or {}).values():
        view = str(cam.get("view", ""))
        if view.startswith("video_") and view not in seen:
            cameras.append(dict(cam))
            seen.add(view)
    return cameras


def _valid_pivot(pivot: Any) -> dict[str, list[float]]:
    """{nasion, pronasale, subnasale} → [x, y, z] metre. Bozuksa boş: arayüz burnu mesh'ten tahmin eder."""
    try:
        points = {name: [float(c) for c in pivot[name]] for name in PIVOT_KEYS}
    except (KeyError, TypeError, ValueError):
        return {}
    if any(len(p) != 3 or not all(math.isfinite(c) for c in p) for p in points.values()):
        return {}
    return points


def _pose_profiles(ctx: Context) -> set[str]:
    """Kamerası yalnız YOLO-pose noktalarına oturan görünümler (dokuda kontura hizalanır: _register_profiles)."""
    return {
        c["view"]
        for c in ctx.cameras
        if getattr(ctx.observations.get(c["view"]), "source", "mediapipe") == "yolo_pose"
    }


def _prepare_texture(ctx: Context) -> None:
    """Dokunun yalnız fotoğraflara bağlı girdilerini (kişi maskeleri, profil silüetleri, büyük fotoğraflar) arka planda
    hazırlatır: saç katmanı kurulurken çıkarlar. Doku aşaması onları _prepared ile alır; başlatılamayanı orada çıkarır."""
    try:
        from app.pipeline.segmentation import person_silhouette, segment
    except Exception:
        log.exception("dokunun girdileri önden hazırlanamadı")
        return
    views = {c["view"]: img for c in ctx.cameras if (img := _view_image(ctx, c["view"])) is not None}
    masks, files = ThreadPoolExecutor(1), ThreadPoolExecutor(IO_THREADS)  # bölütleme zaten tek tek yapılır (kilit)
    for view, img in views.items():
        ctx.prepared["mask", view] = masks.submit(segment, img, use_yolo=False)
    for view in _pose_profiles(ctx) & set(views):
        ctx.prepared["silhouette", view] = masks.submit(person_silhouette, views[view])
    long_edge = _source_long_edge(get_settings().texture_size)
    for view in set(views) & set(ctx.inputs.photos) if long_edge > LONG_EDGE else ():
        ctx.prepared["source", view] = files.submit(load_image, ctx.inputs.photos[view], long_edge=long_edge)
    masks.shutdown(wait=False)
    files.shutdown(wait=False)


def _prepared(ctx: Context, kind: str, view: str, compute: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """compute(*args, **kwargs); _prepare_texture başlattıysa onun sonucu ya da hatası."""
    job = ctx.prepared.pop((kind, view), None)
    return compute(*args, **kwargs) if job is None else job.result()


def _stage_texture(ctx: Context) -> None:
    if ctx.vertices is None:  # oturtma yok ya da başarısız → yer tutucu geometri + ön kamera
        _placeholder_geometry(ctx)
    try:
        _bake(ctx)
    except Exception:
        log.exception("doku başarısız, yalnız ön izdüşüme geçiliyor")
        _warn(ctx, "TEXTURE_FALLBACK")
        _front_projection_texture(ctx)
    if ctx.inputs.video is not None and not any(c["view"].startswith("video_") for c in ctx.cameras):
        log.warning("video verildi ama hiçbir karesi modele katılmadı")
        _warn(ctx, "VIDEO_NOT_USED")


def _bake(ctx: Context) -> None:
    assert ctx.vertices is not None and ctx.faces is not None
    atlas = ctx.atlas if _atlas_fits(ctx.atlas, ctx) else _atlas_for(ctx.vertices, ctx.faces)
    has_oblique = any(c["view"] in ("right45", "left45") for c in ctx.cameras)
    # YOLO-pose yedek profillerinde kulak/yanak noktası yoktur, kamera düzlem içinde birkaç derece dönüktür: 45°
    # kameralar varken olduğu gibi dokuya girerse burun sırtında dikiş ve kulakta çift görüntü yapar. Bu kameralar
    # yüzün ön konturuna hizalanır (texture/profile_align.py); hizalanan profil yalnız yanak arkasını (kulak, kulak
    # arkası, yan saç) dokur, hizalanamayan dışarıda kalır. Profilsiz o bant 45° fotoğraflardan çok eğik açıyla
    # görülüp cilt rengine boyanıyor, kulak arkasında saçsız kahverengi leke kalıyordu.
    profiles = _pose_profiles(ctx) if has_oblique else set()
    views = [
        (Camera.from_dict(c), img) for c in ctx.cameras if (img := _view_image(ctx, c["view"])) is not None
    ]
    masks_by_view: dict[str, Any] | None = None
    try:
        from app.pipeline.segmentation import segment

        masks_by_view = {
            cam.view: _prepared(ctx, "mask", cam.view, segment, img, use_yolo=False) for cam, img in views
        }
    except Exception:
        log.exception("doku için kişi maskesi çıkarılamadı, maskesiz devam ediliyor")
        _warn(ctx, "SEGMENTATION_MISSING")
    side_views: set[str] = set()
    if profiles:
        views, side_views = _register_profiles(ctx, views, masks_by_view, profiles)
    size = get_settings().texture_size
    degraded: list[str] = []  # atlanan iç adımlar → TEXTURE_DEGRADED
    sources: dict[str, np.ndarray] | None = None
    try:
        sources = _texture_sources(ctx, [cam for cam, _ in views], size, degraded)
    except Exception:
        log.exception("yüksek çözünürlüklü doku kaynakları hazırlanamadı, kamera görüntüleri kullanılıyor")
        degraded.append("hires_sources")
    eye_masks: dict[str, np.ndarray] | None = None
    try:
        eye_masks = _eye_aperture_masks(ctx, views)
    except Exception:
        log.exception("göz açıklığı maskesi çıkarılamadı, göz bölge kuralı atlanıyor")
        degraded.append("eye_masks")
    # Saçlı modelde başın arkası ve kulaklar kayar (_head_under_hair): doku kaymış yere pişer, yoksa kulağın rengi
    # fotoğrafta modelin eski kulağının düştüğü yerden gelirdi. Yüz kaymaz, dokusu aynı kalır.
    shift = getattr(ctx.hair, "head_offset", None)
    head = ctx.vertices if shift is None else ctx.vertices + shift
    patch = hairline = None
    if ctx.hair is not None:
        try:
            from app.pipeline.scan.ear_texture import ear_patch

            patch = ear_patch(ctx.hair, head, ctx.faces, views, masks_by_view)
        except Exception:
            log.exception("kulağın dokusu taramadan hazırlanamadı, fotoğrafların dokusu kalıyor")
            degraded.append("ear_texture")
        if ctx.hair.line_distance is not None:
            hairline = ctx.hair.distance_to_line
    head_texture: Future[Any] = Future()  # kafanın bitmiş dokusu ve açılımı
    hair_job: Future[Any] | None = None

    def start_hair(curve: Any) -> None:
        nonlocal hair_job
        hair_job = in_background(_texture_hair, ctx, head, size, curve, views, masks_by_view, head_texture)

    try:
        result = bake_texture(
            head,
            ctx.faces,
            atlas,
            views,
            size,
            masks=masks_by_view,
            eye_masks=eye_masks,
            sources=sources,
            side_only=side_views,
            patch=patch,
            hairline=hairline,
            on_tone=None if ctx.hair is None else start_hair,
        )
        degraded += getattr(result, "degraded", [])
        if ctx.hair is not None:
            if hair_job is None:
                start_hair(getattr(result, "video_tone", None))
            _finish_hair(ctx, hair_job, head_texture, result, atlas, degraded)
    finally:
        head_texture.cancel()  # kafanın dokusu yapılamadıysa saçınki onu beklemesin
    if degraded:
        log.warning("doku bazı iç adımları atladı: %s", sorted(set(degraded)))
        _warn(ctx, "TEXTURE_DEGRADED")
    normals = export.vertex_normals(ctx.vertices, ctx.faces)  # kaynak topolojide → dikişte gölge kırığı yok
    ctx.mesh = export.MeshData(
        vertices=ctx.vertices[atlas.vmapping],
        faces=atlas.faces,
        uvs=atlas.uvs,
        vertex_map=atlas.vmapping,
        normals=normals[atlas.vmapping],
    )
    ctx.texture_jpeg = result.jpeg


def _texture_hair(
    ctx: Context,
    head: np.ndarray,
    size: int,
    curve: Any,
    views: list[tuple[Camera, np.ndarray]],
    masks: dict[str, Any] | None,
    head_texture: Future[Any],
) -> Any:
    """Saç katmanının dokusu, taramanın 4K karelerinden (scan/hair_texture.py). Kafanınkiyle yan yana hazırlanır; yalnız
    son kısmı kafanın bitmiş dokusunu bekler (çizginin dışındaki şerit ona uyar)."""
    from app.pipeline.scan.hair_texture import texture_hair

    return texture_hair(ctx.hair, head, ctx.faces, size, curve, views, masks, head_texture.result)


def _finish_hair(
    ctx: Context, job: Future[Any], head_texture: Future[Any], head_result: Any, atlas: Any, degraded: list[str]
) -> None:
    """Kafanın bitmiş dokusunu (head_result, atlas) saçınkini hazırlayan işe (_texture_hair) verir ve sonucu alır.
    Yapılamazsa saç eskisi gibi vertex renklidir: saydam kenar kesilir, renk dokunun video ton eğrisiyle fotoğraf tonuna
    getirilir."""
    hair = ctx.hair
    curve = getattr(head_result, "video_tone", None)
    try:
        import cv2

        bgr = cv2.imdecode(np.frombuffer(head_result.jpeg, np.uint8), cv2.IMREAD_COLOR)
        head_texture.set_result(None if bgr is None else (bgr[..., ::-1], atlas))
        hair.uvs, hair.texture_jpeg, info = job.result()
        log.info("saçın dokusu: %s", info)
        return
    except Exception:
        log.exception("saçın dokusu yapılamadı; saç vertex renkli")
        degraded.append("hair_texture")
    try:
        from app.pipeline.scan.hair import tone_colors

        ctx.hair = hair.opaque()
        ctx.hair.colors = tone_colors(ctx.hair.colors, curve)
    except Exception:
        log.exception("saç rengi fotoğraf tonuna getirilemedi; video tonu kalıyor")
        degraded.append("hair_tone")


def _register_profiles(
    ctx: Context,
    views: list[tuple[Camera, np.ndarray]],
    masks: dict[str, Any] | None,
    profiles: set[str],
) -> tuple[list[tuple[Camera, np.ndarray]], set[str]]:
    """YOLO-pose profil kameralarını ön kontura hizalar. Hizalanan görünüm yan görünüm olur ve metadata.cameras'taki
    kamerası (bindirme) güncellenir; hizalanamayan ya da maskesi olmayan profil dokudan çıkarılır (eski
    davranış) ve PROFILE_MISALIGNED uyarısı döner."""
    from app.pipeline.texture.profile_align import flame_profile_anchors, register_profile

    assert ctx.vertices is not None and ctx.faces is not None
    anchors = flame_profile_anchors(ctx.vertices, ctx.faces) if ctx.topology == "FLAME2023" else None
    kept: list[tuple[Camera, np.ndarray]] = []
    side: set[str] = set()
    for cam, img in views:
        if cam.view not in profiles:
            kept.append((cam, img))
            continue
        person = _profile_silhouette(ctx, cam.view, img, getattr((masks or {}).get(cam.view), "person", None))
        reg = None
        if anchors is not None and person is not None:
            try:
                reg = register_profile(ctx.vertices, ctx.faces, cam, person, anchors)
            except Exception:
                log.exception("profil hizalanamadı (%s), dokudan çıkarılıyor", cam.view)
        if reg is None:
            _warn(ctx, "PROFILE_MISALIGNED")
            continue
        kept.append((reg.camera, img))
        side.add(cam.view)
        for c in ctx.cameras:
            if c["view"] == cam.view:
                c.update(K=reg.camera.K.tolist(), R=reg.camera.R.tolist(), t=reg.camera.t.tolist())
    return kept, side


def _profile_silhouette(
    ctx: Context, view: str, img: np.ndarray, coarse: np.ndarray | None
) -> np.ndarray | None:
    """Profil konturu için kişi maskesi (segmentation.person_silhouette); çıkarılamazsa kaba maske."""
    try:
        from app.pipeline.segmentation import person_silhouette

        fine = _prepared(ctx, "silhouette", view, person_silhouette, img)
    except Exception:
        log.exception("profil silüeti kırpmalarla çıkarılamadı, kaba maske kullanılıyor")
        return coarse
    return coarse if fine is None else fine


def _source_long_edge(size: int) -> int:
    """Dokunun renk örneklediği fotoğrafın uzun kenarı (_texture_sources). size: atlas kenarı."""
    return round(size * TEXTURE_SOURCE_PX_PER_TEXEL)


def _texture_sources(
    ctx: Context, cams: list[Camera], size: int, degraded: list[str] | None = None
) -> dict[str, np.ndarray] | None:
    """Dokunun renk örneklediği yüksek çözünürlüklü fotoğraflar (görünüm → RGB); gerekmiyorsa None.

    Fotoğraf, uzun kenarı en çok atlas kenarı kadar açılır. 4096'lık atlasta 12 MP'lik fotoğraf tam
    çözünürlükte okunur: Set A'da yüzde ~0,11 mm/px, texel ~0,13 mm, 1600 px'lik kamera görüntüsü ~0,28 mm/px.
    Kaynak kamera görüntüsünden büyük değilse o görünüm kamera görüntüsüyle sürer. Ağırlık ve maskeler kamera
    çözünürlüğünde kalır. Okunamayan fotoğrafta o görünüm eski görüntüyle sürer ve `degraded` listesine
    "hires_sources" eklenir.
    """
    long_edge = _source_long_edge(size)
    if long_edge <= LONG_EDGE:
        return None
    out: dict[str, np.ndarray] = {}
    for cam in cams:
        path = ctx.inputs.photos.get(cam.view)
        if path is None:
            continue
        try:
            rgb = _prepared(ctx, "source", cam.view, load_image, path, long_edge=long_edge).rgb
        except Exception:
            log.exception(
                "doku kaynağı yüksek çözünürlükte açılamadı (%s), kamera görüntüsü kullanılıyor", cam.view
            )
            if degraded is not None:
                degraded.append("hires_sources")
            continue
        if max(rgb.shape[:2]) > max(cam.width, cam.height):
            out[cam.view] = rgb
    return out or None


def _eye_aperture_masks(ctx: Context, views: list[tuple[Camera, np.ndarray]]) -> dict[str, np.ndarray] | None:
    """MediaPipe gözlemli görünümlerde kapak konturundan göz açıklığı maskesi (doku bölge kuralı için).

    Hata çağırana (_bake) gider: orada yakalanır ve TEXTURE_DEGRADED olarak bildirilir."""
    from app.pipeline.texture.projection import eye_aperture_mask

    out: dict[str, np.ndarray] = {}
    for cam, _ in views:
        ob = ctx.observations.get(cam.view)
        if ob is None or getattr(ob, "source", "mediapipe") != "mediapipe":
            continue
        mask = eye_aperture_mask(ob.landmarks_px, ob.valid, cam.width, cam.height)
        if mask is not None:
            out[cam.view] = mask
    return out or None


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


def _head_under_hair(ctx: Context) -> export.MeshData:
    """Saçlı GLB'nin kafası: arkası saçın altına alınmış, kulaklar kaymış (scan/hair.tuck_scalp). ctx.vertices
    değişmez: kameralar ve yüzün vertex'leri aynen kalır. Doku da bu kafaya pişirildi (_bake)."""
    assert ctx.mesh is not None and ctx.vertices is not None and ctx.faces is not None
    vertices = ctx.vertices + ctx.hair.head_offset
    normals = export.vertex_normals(vertices, ctx.faces)
    at = ctx.mesh.vertex_map
    return replace(ctx.mesh, vertices=vertices[at], normals=normals[at])


def _stage_export(ctx: Context, out_dir: Path) -> None:
    assert ctx.mesh is not None and ctx.texture_jpeg is not None
    mesh, hair, glb = ctx.mesh, None, None
    if ctx.hair is not None:
        try:
            h = ctx.hair
            hair = export.HairData(h.vertices, h.faces, h.colors, h.uvs, h.alpha, h.texture_jpeg)
            if ctx.hair.head_offset is not None:
                mesh = _head_under_hair(ctx)
            glb = export.write_glb(out_dir / "model.glb", mesh, ctx.texture_jpeg, hair)
        except Exception:
            log.exception("saçlı GLB yazılamadı; saçsız yazılıyor")
            _warn(ctx, "HAIR_NOT_USED")
            mesh, hair = ctx.mesh, None
    if glb is None:
        glb = export.write_glb(out_dir / "model.glb", mesh, ctx.texture_jpeg)
    try:
        export.write_zip(out_dir / "export.zip", mesh, ctx.texture_jpeg, glb, hair)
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
    """Oturtma yok, kapalı ya da başarısız: yer tutucu kafa. Neden günlükte; kurulum eksiği make doctor'da."""
    _warn(ctx, "PLACEHOLDER_HEAD")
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
    """Açılışta ağır içe aktarmalar, modeller ve UV raster (süre ölçümüne girmez). Hata akışı durdurmaz."""
    t0 = time.perf_counter()
    settings = get_settings()
    try:
        import cv2  # noqa: F401
        import open3d  # noqa: F401

        _placeholder_atlas().raster(settings.texture_size)
    except Exception:
        log.exception("ısınma tamamlanamadı (pipeline bağımlılıkları kurulu mu? make setup-pipeline)")
        return
    if settings.enable_fitting:
        _warmup_flame(settings.texture_size)
        _warmup_landmarks()
    log.info("ısınma bitti: %.2f sn", time.perf_counter() - t0)


def _warmup_flame(texture_size: int) -> None:
    """FLAME şablonu, LBS katmanı, MediaPipe gömmesi ve FLAME atlası (xatlas + raster) bir kez hazırlanır.

    Atlas xatlas'tır: FLAME'in kendi UV düzeni ticari kullanıma kapalı pakette (THIRD_PARTY_LICENSES.md).
    """
    try:
        from app.config import resolve_device
        from app.pipeline.flame.embedding import flame_pivot, load_mp_flame_embedding
        from app.pipeline.flame.model import load_flame_data, load_flame_model

        data = load_flame_data()
        prepare_topology(data.v_template, data.faces).raster(texture_size)
        load_mp_flame_embedding()  # yoksa şablondan üretilir: ilk işe değil açılışa yük
        flame_pivot(data.v_template)  # pivot indeksleri önbelleğe
        load_flame_model(device=resolve_device(get_settings().device))
    except ImportError:
        log.warning("FLAME modülü yok; akış yer tutucu kafayla çalışır")
    except FileNotFoundError:
        log.warning("FLAME modeli yok (assets/flame/, kayıtlı indirme); akış yer tutucu kafayla çalışır")
    except Exception:
        log.exception("FLAME ısınması tamamlanamadı; ilk iş yavaş olabilir")


def _warmup_landmarks() -> None:
    try:
        from app.pipeline.landmarks import warmup as warmup_landmarks

        warmup_landmarks()
    except ImportError:
        log.warning("landmarks modülü yok; ısınması atlandı")
    except Exception:
        log.exception("landmarks ısınması tamamlanamadı")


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
        problem = issue("PIPELINE_FAILED")
        store.update(
            job_id,
            status="error",
            error=problem,
            elapsed_s=timer.elapsed,
            timings=dict(timer.timings),
            warnings=ctx.warnings,
        )
