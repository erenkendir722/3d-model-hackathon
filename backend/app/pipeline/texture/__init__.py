"""Doku: fotoğrafların UV atlasına izdüşümü ve harmanlanması (F4). Sahip: Eren.

    uv_raster.py   UV atlası (xatlas ya da FLAME UV) + texel → üçgen + barycentric (bir kerelik)
    projection.py  texel 3D noktası/normali → her görünüme izdüşüm; görünürlük (Open3D RaycastingScene);
                   ağırlık = görünürlük × max(0, n·v)^k × kenar sönümü
    blending.py    v1 ağırlıklı ortalama, push-pull dolgu (padding dahil); v2 renk eşitleme (L*a*b*)
    multiband.py   v2 çok bantlı harmanlama (UV Laplacian piramidi; BURUN_TEXTURE_MULTIBAND), hata → v1
    hair_fill.py   görülmeyen kafa arkası, ense, tepe, boyun: gerçek saç ve deri texel'lerinden; hata → sentetik
    nostril.py     burun deliğinin açıklığı ve rengi o kişinin fotoğraflarından; kanıt yoksa sabit eşik
    detail.py      ayrıntı dengeleme: yumuşak fotoğrafın en ince bantları ön fotoğrafa göre yükseltilir
    seam_level.py  yüzde dikiş düzleme: kaba ton UV adası sınırında basamak yapmaz; hata → çok bantlı sonuç
    gpu.py, projection_gpu.py, multiband_gpu.py
                   CUDA varsa görünüm ağırlığı, çok bantlı harmanlama ve atlas dolgusu torch ile GPU'da
                   (BURUN_TEXTURE_GPU); GPU hata verirse aynı adım CPU'da

bake_texture(...) mesh'ten bağımsızdır: yer tutucu kafada da oturtulmuş FLAME'de de aynı çalışır.
"""

import logging
import time
from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.pipeline.export import vertex_normals
from app.pipeline.parallel import in_background, rowwise
from app.pipeline.texture.blending import (
    ColorCorrection,
    ToneCurve,
    apply_correction,
    apply_tone,
    color_correction,
    fit_tone_curve,
    mask_samples,
    push_pull,
    sample,
    seed_flame_back_of_head,
    to_jpeg,
)
from app.pipeline.texture.hair_fill import fill_back_of_head
from app.pipeline.texture.multiband import blend_views
from app.pipeline.texture.nostril import fit_nostril_opening
from app.pipeline.texture.projection import (
    EYE_MASK_MARGIN_PX,
    FLAME_HEAD_VERTEX_COUNT,
    FLAME_VERTEX_COUNT,
    Camera,
    Visibility,
    clothes_fade,
    flame_ear_region,
    flame_eye_region,
    flame_front_lock,
    flame_nostril_cavity,
    foreground_mask_weight,
    side_zone,
    texel_surface,
    texture_foreground,
    view_weights,
)
from app.pipeline.texture.seam_level import level_face
from app.pipeline.texture.uv_raster import UVAtlas

log = logging.getLogger(__name__)


@dataclass
class BakeResult:
    jpeg: bytes
    coverage: dict[str, float]  # görünüm → ağırlık aldığı texel oranı
    unseen: float  # hiçbir görünümden görülmeyip dolguyla doldurulan texel oranı
    timings: dict[str, float] = field(default_factory=dict)
    corrections: dict[str, ColorCorrection] = field(default_factory=dict)  # yalnız eşitleme açıksa
    video_tone: ToneCurve | None = None  # video kareleri fotoğraflara uydurulduysa uygulanan eğri
    # Hata yüzünden atlanan iç adımlar (ör. "multiband"): orkestratör TEXTURE_DEGRADED uyarısı verir
    degraded: list[str] = field(default_factory=list)


# Eşitlemede örtüşme sayılması için iki tarafın da en az bu ağırlıkla görmesi gerekir (kenar/eğik texel'ler dışarıda).
OVERLAP_MIN_WEIGHT = 0.2
# Video karesi ağırlık çarpanı: fotoğrafın iyi gördüğü yerde geri planda kalır, yalnız fotoğrafın eğik ya da hiç
# görmediği yeri doldurur. Ön video karesi ön fotoğrafla aynı açıdadır; eşit ağırlıkta ikisi ortalanıp bulanıklaşıyordu.
# 0,15'te yüzeye ~50°'ye kadar eğik bakan fotoğraf, dik bakan video karesine baskın gelir. 0,3'te yanaklar ve şakaklar
# video karelerinden geliyordu: kareler bulanık ve otomatik pozlamaları fotoğraflardan ±6 L* farklı (Set A: sol
# şakakta 25 × 56 mm'lik açık şerit). Set B (9 Aralık): keskinlik 0,82 → 0,89, dokunun en iyi fotoğraftan sapması
# (üst yüz, 5 mm hücre) std 4,1 → 2,4 L*; göreli renk farkı medyanı 5,16 → 5,14.
VIDEO_VIEW_WEIGHT = 0.15
# Çok bantlı harmanlamada görünüm baskınlığı: ağırlık × (w / w_max)^q. İnce bantlarda (gözenek, kirpik) her texel'i
# en iyi gören tek görünüm verir; kaba bantlarda (renk, ışık) ağırlık piramitte bulanıklaştığı için yine geniş karışır.
# Ölçüm (ön fotoğraf, yanak/çene): eşit ağırlıkta 1-2 mm kayık görünümler ortalanınca keskinlik yarıya düşüyordu.
VIEW_DOMINANCE_POWER = 6.0
EAR_DOMINANCE_POWER = 4.0  # kulak kıvrımları: 45° ile 90° üst üste binip çift kulak yapmasın (v1 dahil)
# Yan görünüm ağırlık çarpanı: 45° fotoğrafın iyi gördüğü kulak/yan saçta 45° baskın kalır, profil yalnız 45°'nin
# eğik ya da hiç görmediği yeri (kulak arkası, ense) verir. FLAME kulağı gerçek kulakla tam örtüşmediği için iki açı
# aynı anda tutmaz; ölçüm (kepçe ΔE 45°/90°): 1.0 → 16/5, 0.1 → 10/9, 0.05 → 7/12; kulak arkası hepsinde 4-5 (eski 18).
SIDE_VIEW_WEIGHT = 0.1
VIEW_WORKERS = 3  # aynı anda izdüşürülen görünüm: 4096'da her biri ~0,9 GB GPU belleği ister, 3'ten fazlası hızlandırmaz


def dominate(weights: list[np.ndarray], power: np.ndarray | float) -> list[np.ndarray]:
    """Görünüm baskınlığı: w × (w / w_max)^power (texel başına; power skaler ya da (M,)). Sıfır ağırlık sıfır kalır,
    en iyi görünümün ağırlığı değişmez (kapsama aynı kalır).

    Üs yalnız ağırlığın sıfır olmadığı (üs dizi ise üssün de sıfır olmadığı) texel'lerde alınır: 4096²'de görünüm
    başına texel'lerin ~%30'u, kulak baskınlığında çok daha azı. Öbür texel'lerde sonuç zaten w'dir (0 ya da w × 1);
    değerler bütün diziyle yapılan hesapla aynıdır."""
    p = np.asarray(power, np.float32)

    def rows(p: np.ndarray, *weights: np.ndarray) -> tuple[np.ndarray, ...]:
        w_max = weights[0].copy()
        for w in weights[1:]:
            np.maximum(w_max, w, out=w_max)
        np.maximum(w_max, 1e-8, out=w_max)
        out = []
        for w in weights:
            sel = np.flatnonzero(w > 0) if p.ndim == 0 else np.flatnonzero((w > 0) & (p > 0))
            ws = w[sel]
            d = w.copy()
            d[sel] = ws * (ws / w_max[sel]) ** (p if p.ndim == 0 else p[sel])
            out.append(d)
        return tuple(out)

    return list(rowwise(rows, p, *weights) if p.ndim else rowwise(lambda *w: rows(p, *w), *weights))


def _hair_fraction(*pairs: np.ndarray) -> np.ndarray:
    """(M,) [0, 1] texel'in saç oranı. pairs: görünüm başına ağırlık (M,) ve saç maskesindeki değer (M,), sırayla."""
    acc, total = (np.zeros(len(pairs[0]), np.float32) for _ in range(2))
    for w, in_hair in zip(pairs[::2], pairs[1::2], strict=True):
        acc += w * in_hair
        total += w
    return np.where(total > 0, acc / np.maximum(total, 1e-12), 0.0).astype(np.float32)


def _device_texels(
    points: np.ndarray, normals: np.ndarray, front_lock: np.ndarray | None, ear_mask: np.ndarray | None
) -> Any | None:
    """Görünüm ağırlığı GPU'da hesaplanacaksa texel'lerin GPU kopyası (projection_gpu.DeviceTexels), yoksa None."""
    from app.pipeline.texture.gpu import texture_device

    device = texture_device()
    if device is None:
        return None
    try:
        from app.pipeline.texture.projection_gpu import DeviceTexels

        return DeviceTexels(points, normals, front_lock, ear_mask, device)
    except Exception:  # GPU belleği, sürücü: görünüm ağırlığı CPU'da
        log.warning("texel'ler GPU'ya yüklenemedi; görünüm ağırlığı CPU'da", exc_info=True)
        return None


def off_front_deg(cam: Camera) -> float:
    """Kameranın bakış yönü ile ön görünüm (−Z'ye bakış) arasındaki açı. Ön = 0°, profil ≈ 90°."""
    forward = np.asarray(cam.R, np.float64)[2]  # kamera +z ekseni dünya çerçevesinde
    return float(np.degrees(np.arccos(np.clip(-forward[2] / max(np.linalg.norm(forward), 1e-12), -1.0, 1.0))))


def equalize_rank(cam: Camera) -> tuple[bool, bool, float]:
    """Eşitleme sırası: önce ön fotoğraf (referans), sonra öbür fotoğraflar, en son video kareleri; her grupta
    önden yana. Yalnız açıya bakılırsa kafa öne eğikken ön video karesi ön fotoğraftan önce gelip referans oluyor,
    HDR videonun parlaklığı bütün fotoğraflara taşınıyordu (ön fotoğraf L × 1,4)."""
    return (cam.view.startswith("video_"), cam.view != "front", off_front_deg(cam))


def bake_texture(
    vertices: np.ndarray,
    faces: np.ndarray,
    atlas: UVAtlas,
    views: list[tuple[Camera, np.ndarray]],
    size: int,
    equalize: bool | None = None,
    masks: dict[str, Any] | None = None,
    eye_masks: dict[str, np.ndarray] | None = None,
    multiband: bool | None = None,
    video_tone: bool | None = None,
    sources: dict[str, np.ndarray] | None = None,
    side_only: Collection[str] | None = None,
    detail: bool | None = None,
    seam_level: bool | None = None,
    patch: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    hairline: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    on_tone: Callable[[ToneCurve | None], None] | None = None,
) -> BakeResult:
    """equalize: görünümler önden yana sırayla işlenir; her biri, önceki görünümlerle örtüşen texel'lerde
    birikmiş renge L*a*b* ile uydurulur (ön görünüm referanstır). None → ayar (BURUN_TEXTURE_EQUALIZE).
    masks: görünüm → Masks; kenar sönümü (kıyafet ve arka plan dışarıda), saç örnekleri (kafa arkası dolgusu)
    ve video ton eşlemesi için.
    eye_masks: görünüm → (H, W) göz açıklığı maskesi (MediaPipe kapak konturu); FLAME'de göz küresi yalnız
    açıklık içinden, kapak yalnız açıklık dışından örnekler.
    multiband: v1 ağırlıklı ortalamanın yerine çok bantlı harmanlama (multiband.py); hata olursa v1 kalır.
    None → ayar (BURUN_TEXTURE_MULTIBAND).
    video_tone: video kareleri, fotoğrafların deri/saç ton dağılımına uydurulur (HDR videonun ton eşlemesiz
    çözümü ~20 L* parlak çıkar). Fotoğraf ya da maske yoksa atlanır. None → ayar (BURUN_TEXTURE_VIDEO_TONE).
    sources: görünüm → aynı fotoğrafın daha yüksek çözünürlüklü hâli (aynı en-boy oranı). Ağırlık, maske ve
    görünürlük kamera çözünürlüğünde kalır; yalnız renk bu görüntüden örneklenir (büyük atlasta keskin doku).
    side_only: yalnız yanak arkasını (side_zone) dokuyan görünümler: kontura hizalanmış YOLO-pose profilleri.
    Kulak ve kulak arkası 45° fotoğraflardan yalnız çok eğik açıyla görülür; bu görünümler orayı dik görür.
    detail: çok bantlı harmanlamada ayrıntı dengeleme (detail.py): yumuşak fotoğrafın en ince bantları ön
    fotoğrafa göre ölçülen netlik farkı kadar yükseltilir. None → ayar (BURUN_TEXTURE_DETAIL_EQUALIZE).
    seam_level: çok bantlı harmanlamadan sonra yüzün kaba tonu fotoğrafların ağırlıklı ortalamasından alınır; UV
    adası sınırında ton basamağı, videodan gelen açık-mavi leke kalmaz (seam_level.py). Yalnız FLAME'de.
    None → ayar (BURUN_TEXTURE_SEAM_LEVEL).
    patch: texel'lerin bir kısmını başka kaynaktan alır (taramaya oturmuş kulak, scan/ear_texture.py): (raster,
    texel noktaları, normalleri, video ton eğrisi) → (texel'ler (K,), renk (K, 3), pay (K,) [0, 1]).
    hairline: taramanın saç çizgisi, kafa arkası dolgusu için (hair_fill.fill_back_of_head).
    on_tone: video ton eğrisi belli olunca (eşleme yoksa None ile) çağrılır: saçın dokusu kafanınkini beklemeden başlar."""
    if None in (equalize, multiband, video_tone, detail, seam_level):
        from app.config import get_settings

        settings = get_settings()
        equalize = settings.texture_equalize if equalize is None else equalize
        multiband = settings.texture_multiband if multiband is None else multiband
        video_tone = settings.texture_video_tone if video_tone is None else video_tone
        detail = settings.texture_detail_equalize if detail is None else detail
        seam_level = settings.texture_seam_level if seam_level is None else seam_level
    tone: ToneCurve | None = None
    degraded: list[str] = []
    if video_tone and masks:
        try:
            views, tone = _match_video_tone(views, masks)
        except Exception:  # eşleme isteğe bağlı: hata olursa kareler olduğu gibi kalır
            log.exception("video ton eşlemesi yapılamadı, kareler olduğu gibi kullanılıyor")
            degraded.append("video_tone")
    if on_tone is not None:
        on_tone(tone)
    t0 = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(name: str) -> None:
        nonlocal t0
        now = time.perf_counter()
        timings[name] = round(now - t0, 3)
        t0 = now

    raster = atlas.raster(size)
    normals = vertex_normals(vertices, faces)
    points, texel_n = texel_surface(vertices, faces, normals, raster.tri_id, raster.bary)
    vis = Visibility(vertices, faces)
    is_flame = len(vertices) == FLAME_VERTEX_COUNT
    has_front = any(cam.view == "front" for cam, _ in views)
    has_photo = any(not cam.view.startswith("video_") for cam, _ in views)
    front_lock = rowwise(flame_front_lock, points) if (is_flame and has_front) else None
    ear_mask = rowwise(flame_ear_region, points) if is_flame else None
    regions: _TexelRegions | None = None
    if is_flame:
        try:
            # Burun deliği açıklığı yüze hizalı görünümlerden seçilir; kontura hizalanan profiller dışarıda
            nostril_views = [(cam, img) for cam, img in views if not (side_only and cam.view in side_only)]
            regions = _flame_texel_regions(vertices, faces, normals, raster, points, vis, nostril_views)
        except Exception:  # bölge kuralı isteğe bağlı: doku onsuz da çıkar
            log.exception("doku bölge kuralları kurulamadı, atlanıyor")
            degraded.append("regions")
    device_texels = _device_texels(points, texel_n, front_lock, ear_mask)
    # Kulağın dokusu görünümlere bağlı değil: harmanlama sürerken hazırlanır
    patched = None if patch is None else in_background(patch, raster, points, texel_n, tone)
    lap("setup")

    side_views = {cam.view for cam, _ in views if side_only and cam.view in side_only}
    if len(side_views) == len(views) or not is_flame:
        side_views = (
            set()
        )  # bölge FLAME çerçevesinde tanımlı; yalnız yan görünüm varsa normal görünüm sayılır
    zone = rowwise(side_zone, points) if side_views else None

    def look(view: tuple[Camera, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Görünümün texel ağırlıkları ve piksel konumları, gördüğü texel'lerin saç maskesindeki değeri ve saç pikselleri
        (yalnız yedek, sentetik tohum için). Maskesi olmayan görünümde son ikisi None."""
        cam, image = view
        m_obj = masks.get(cam.view) if masks else None
        fg_w = samples = in_hair = None
        if m_obj is not None and hasattr(m_obj, "person"):
            # Kıyafet pikselleri boyun altına sızmasın; saç ve yüz/boyun derisi korunsun
            try:
                fg_bool = texture_foreground(m_obj)
            except Exception:
                log.exception("doku ön plan maskesi kurulamadı (%s), kişi maskesi kullanılıyor", cam.view)
                degraded.append("foreground")
                fg_bool = m_obj.person
            if getattr(m_obj, "hair", None) is not None and m_obj.hair.shape == image.shape[:2]:
                h_pts = image[m_obj.hair]
                if len(h_pts) >= 100:
                    samples = h_pts[:: max(1, len(h_pts) // 2000)].astype(np.float32)
            fg_w = foreground_mask_weight(fg_bool)
            if fg_w is not None and fg_bool is not m_obj.person:
                try:
                    fade = clothes_fade(m_obj.person, fg_bool)
                    if fade is not None and fade.shape == fg_w.shape:
                        fg_w = fg_w * fade
                except Exception:
                    log.exception("kıyafet kenarı sönümü uygulanamadı (%s), atlanıyor", cam.view)
                    degraded.append("clothes_fade")
        w, px = view_weights(
            points,
            texel_n,
            cam,
            vis,
            fg_weight=fg_w,
            front_lock=front_lock,
            ear_mask=ear_mask,
            device_texels=device_texels,
        )
        if regions is not None:
            try:
                w = _apply_region_validity(
                    w, px, cam, regions, eye_masks.get(cam.view) if eye_masks else None
                )
            except Exception:
                log.exception("bölge geçerliliği uygulanamadı (%s), atlanıyor", cam.view)
                degraded.append("region_validity")
        if cam.view.startswith("video_") and has_photo:
            w = w * np.float32(VIDEO_VIEW_WEIGHT)
        if zone is not None and cam.view in side_views:
            w = w * (zone * np.float32(SIDE_VIEW_WEIGHT))
        hair_mask = getattr(m_obj, "hair", None) if m_obj is not None else None
        if is_flame and hair_mask is not None and hair_mask.shape == (cam.height, cam.width):
            sel = np.flatnonzero(w > 0)
            xi = np.clip(np.round(px[sel, 0]).astype(np.int32), 0, cam.width - 1)
            yi = np.clip(np.round(px[sel, 1]).astype(np.int32), 0, cam.height - 1)
            in_hair = np.zeros(len(w), bool)
            in_hair[sel] = hair_mask[yi, xi]
        return w, px, in_hair, samples

    # Görünümler birbirinden bağımsız: yan yana hesaplanır, sırayla toplanır
    with ThreadPoolExecutor(VIEW_WORKERS) as pool:
        looks = list(pool.map(look, views))
    device_texels = None  # GPU belleği
    per_view_w = [w for w, _, _, _ in looks]
    per_view_px = [px for _, px, _, _ in looks]
    hair_samples = [samples for _, _, _, samples in looks if samples is not None]
    coverage = {cam.view: round(float((w > 0).mean()), 3) for (cam, _), w in zip(views, per_view_w, strict=True)}
    # Texel'in saç oranı: görünümün saç maskesi, renkle aynı ağırlıkla (hair_fill sınıfı: saç ya da deri)
    hair_frac: np.ndarray | None = None
    in_masks = [(w, in_hair) for w, _, in_hair, _ in looks if in_hair is not None]
    if any(w.any() for w, _ in in_masks):
        hair_frac = rowwise(_hair_fraction, *(x for pair in in_masks for x in pair))
    del looks, in_masks
    lap("views")
    # Kulak bölgesinde en dik gören tek görünüm baskın olsun (45° ile 90° üst üste binip çift kulak yapmasın)
    if ear_mask is not None and len(per_view_w) > 1:
        per_view_w = dominate(per_view_w, EAR_DOMINANCE_POWER * ear_mask)
    if sources:
        views, per_view_px = hires_sampling(views, per_view_px, sources, degraded)

    use_multiband = multiband and len(views) > 1  # tek görünümde sonuç v1 ile aynıdır
    # v1 (ağırlıklı ortalama) çok bantlı harmanlama kapalıysa sonucun kendisi, eşitleme açıksa düzeltmelerin
    # kaynağıdır. Yalnız yedekse önceden hesaplanmaz (4096'da ~2,5 sn): çok bantlı harmanlama başarısız olursa
    # o zaman hesaplanır. DEBUG günlükte dikiş ölçüsü (v1 → çok bantlı) için yine hesaplanır.
    seam_log = log.isEnabledFor(logging.DEBUG)
    corrections: dict[str, ColorCorrection] = {}
    texel_color: np.ndarray | None = None
    if not use_multiband or equalize or seam_log:
        texel_color, wsum, corrections = _blend_v1(views, per_view_w, per_view_px, equalize)
    else:
        wsum = np.zeros(len(points), np.float32)
        for w in per_view_w:
            wsum += w
    covered = wsum > 1e-6
    seen = covered  # görünümlerden gelen texel'ler; bölge dolgusu yeni dizi döndürür, bu değişmez
    unseen = round(float(1 - covered.mean()), 3)
    lap("blend")
    if use_multiband:
        mb_weights = dominate(per_view_w, VIEW_DOMINANCE_POWER) if VIEW_DOMINANCE_POWER > 0 else per_view_w
        blended = blend_views(
            raster.texel_index,
            size,
            views,
            mb_weights,
            per_view_px,
            corrections,
            front_lock,
            v1=texel_color if seam_log else None,
            detail_weights=per_view_w if detail else None,
        )
        del mb_weights
        if blended is not None and seam_level and is_flame:

            def color_of(i: int, texels: np.ndarray) -> np.ndarray:
                colors = sample(views[i][1], per_view_px[i][texels])
                correction = corrections.get(views[i][0].view)
                return apply_correction(colors, correction) if correction is not None else colors

            try:
                blended = level_face(
                    vertices,
                    faces,
                    atlas,
                    raster,
                    points,
                    blended,
                    covered,
                    None if regions is None else regions.cavity,
                    front_lock,
                    [cam.view for cam, _ in views],
                    per_view_w,
                    color_of,
                )
            except Exception:  # isteğe bağlı: çok bantlı sonuç olduğu gibi kalır
                log.exception("yüzde dikiş düzlenemedi, atlanıyor")
                degraded.append("seam_level")
        if blended is not None:
            if texel_color is None:
                texel_color = np.zeros((len(points), 3), np.float32)
            texel_color[covered] = blended[covered]
        else:  # hata: v1 kalır (uyarı günlükte)
            degraded.append("multiband")
            if texel_color is None:
                texel_color, _, _ = _blend_v1(views, per_view_w, per_view_px, equalize)
        lap("multiband")
    assert texel_color is not None
    if patched is not None:
        try:
            at, color, share = patched.result()
            share = np.where(covered[at], share, 1.0)[:, None].astype(np.float32)
            texel_color[at] += share * (color - texel_color[at])
            covered = covered.copy()
            covered[at] = True
        except Exception:  # isteğe bağlı: orada fotoğrafların dokusu kalır
            log.exception("taramadan kulak dokusu alınamadı, fotoğrafların dokusu kalıyor")
            degraded.append("ear_texture")
        lap("patch")
    if regions is not None:  # bölge dolgusu harmanlamadan sonra, kafa arkası dolgusundan önce
        try:
            covered = _fill_flame_regions(texel_color, covered, points, regions, ear_mask)
        except Exception:
            log.exception("doku bölge dolgusu yapılamadı, atlanıyor")
            degraded.append("region_fill")
        lap("regions")

    fill_covered = covered
    if is_flame:
        try:
            texel_color, fill_covered = fill_back_of_head(
                faces,
                raster.tri_id,
                raster.bary,
                points,
                texel_n,
                texel_color,
                covered,
                seen,
                hair_frac=hair_frac,
                head_vertex_count=FLAME_HEAD_VERTEX_COUNT,
                exclude=None if ear_mask is None else ear_mask > 0.3,
                hairline=hairline,
            )
        except Exception:
            log.exception("kafa arkası gerçek saç ve deriyle doldurulamadı, sentetik tohuma düşülüyor")
            degraded.append("back_fill")
            if masks is not None:
                texel_color, fill_covered = seed_flame_back_of_head(
                    texel_color, covered, points, texel_n, hair_samples
                )
        # Yedek: kafa arkası dolgusu boynu doldurmadıysa (hata, yetersiz kaynak) ön ve yan boyun en yakın
        # görülen boyun derisinden dolar. push_pull'a kalırsa UV komşusundan koyu mor leke taşınıyordu.
        fill_covered = fill_covered.copy()
        _fill_neck(texel_color, fill_covered, points)
        lap("back_fill")

    flat = np.zeros((size * size, 3), np.float32)
    flat[raster.texel_index[fill_covered]] = texel_color[fill_covered]
    mask = np.zeros(size * size, bool)
    mask[raster.texel_index[fill_covered]] = True
    texture = _fill_atlas(flat.reshape(size, size, 3), mask.reshape(size, size))
    lap("fill")
    jpeg = to_jpeg(texture)
    lap("encode")
    log.info("doku: %s px, kapsama %s, görülmeyen %.1f%%, süreler %s", size, coverage, unseen * 100, timings)
    if corrections:
        log.info(
            "renk eşitleme (L çarpanı, a, b): %s",
            {k: (c.l_gain, c.a_shift, c.b_shift) for k, c in corrections.items()},
        )
    return BakeResult(
        jpeg=jpeg,
        coverage=coverage,
        unseen=unseen,
        timings=timings,
        corrections=corrections,
        video_tone=tone,
        degraded=sorted(set(degraded)),
    )


def _blend_v1(
    views: list[tuple[Camera, np.ndarray]],
    per_view_w: list[np.ndarray],
    per_view_px: list[np.ndarray],
    equalize: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, ColorCorrection]]:
    """v1 ağırlıklı ortalama. Döner: texel rengi (görülmeyenler 0), ağırlık toplamı ve eşitleme düzeltmeleri.

    equalize: görünümler önden yana sırayla işlenir; her biri, önceki görünümlerle örtüşen texel'lerde birikmiş
    renge L*a*b* ile uydurulur (ön görünüm referanstır)."""
    m = len(per_view_w[0])
    acc = np.zeros((m, 3), np.float32)
    wsum = np.zeros(m, np.float32)
    corrections: dict[str, ColorCorrection] = {}
    order = list(range(len(views)))
    if equalize:
        order.sort(key=lambda i: equalize_rank(views[i][0]))
    for i in order:
        cam, image = views[i]
        w, px = per_view_w[i], per_view_px[i]
        seen = w > 0
        if not seen.any():
            continue
        colors = sample(image, px[seen])
        if equalize and wsum.any():
            ws, prior = w[seen], wsum[seen]
            overlap = (ws > OVERLAP_MIN_WEIGHT) & (prior > OVERLAP_MIN_WEIGHT)
            reference = acc[seen][overlap] / prior[overlap, None]
            corrections[cam.view] = color_correction(reference, colors[overlap])
            colors = apply_correction(colors, corrections[cam.view])
        acc[seen] += colors * w[seen, None]
        wsum += w
    covered = wsum > 1e-6
    texel_color = np.zeros((m, 3), np.float32)
    texel_color[covered] = acc[covered] / wsum[covered, None]
    return texel_color, wsum, corrections


def _fill_atlas(color: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Atlasın boş texel'lerini push-pull ile doldurur: GPU'da (multiband_gpu.push_pull), olmazsa CPU'da
    (blending.push_pull). İki yol aynı yöntemdir; fark yuvarlama düzeyindedir."""
    from app.pipeline.texture.gpu import texture_device

    device = texture_device()
    if device is not None:
        try:
            import torch

            from app.pipeline.texture.multiband_gpu import push_pull as push_pull_torch

            with torch.no_grad():
                values = torch.as_tensor(np.ascontiguousarray(color, np.float32), device=device).permute(2, 0, 1)
                known = torch.as_tensor(np.ascontiguousarray(covered, bool), device=device)
                return push_pull_torch(values, known).permute(1, 2, 0).contiguous().cpu().numpy()
        except Exception:  # GPU belleği, sürücü: aynı sonuç CPU'da
            log.warning("atlas dolgusu GPU'da yapılamadı; CPU'da yeniden", exc_info=True)
    return push_pull(color, covered)


# Yüksek çözünürlüklü kaynak, kamera görüntüsüyle iki eksende aynı oranda ölçeklenmiş olmalı (hires_sampling).
SOURCE_ASPECT_TOL = 0.01


def hires_sampling(
    views: list[tuple[Camera, np.ndarray]],
    per_view_px: list[np.ndarray],
    sources: dict[str, np.ndarray],
    degraded: list[str] | None = None,
) -> tuple[list[tuple[Camera, np.ndarray]], list[np.ndarray]]:
    """Renk örneklemesini yüksek çözünürlüklü kaynağa taşır: görüntü değişir, piksel konumu ölçeklenir.

    Piksel merkezi kuralı: x_yüksek = (x + 0,5) · s − 0,5. Oranı tutmayan ya da büyük olmayan kaynak
    atlanır ve `degraded` listesine "hires_sources" eklenir."""
    out_views, out_px = [], []
    for (cam, image), px in zip(views, per_view_px, strict=True):
        hi = sources.get(cam.view)
        if hi is not None and hi.ndim == 3 and hi.shape[2] == 3:
            sx, sy = hi.shape[1] / cam.width, hi.shape[0] / cam.height
            if sx > 1.0 and abs(sx - sy) <= SOURCE_ASPECT_TOL * sx:
                out_views.append((cam, hi))
                scale = np.float32(sx)
                out_px.append(rowwise(lambda p, s=scale: ((p + 0.5) * s - 0.5).astype(np.float32), px))
                continue
            log.warning(
                "yüksek çözünürlüklü kaynak uymuyor (%s: %s), kamera görüntüsü kullanılıyor",
                cam.view,
                hi.shape,
            )
            if degraded is not None:
                degraded.append("hires_sources")
        out_views.append((cam, image))
        out_px.append(px)
    return out_views, out_px


def _match_video_tone(
    views: list[tuple[Camera, np.ndarray]], masks: dict[str, Any]
) -> tuple[list[tuple[Camera, np.ndarray]], ToneCurve | None]:
    """Video karelerini (video_<i>) fotoğrafların deri ve saç ton dağılımına uydurur. Tüm kareler aynı
    kameradan geldiği için tek eğri: kareler havuzlanır, fotoğraflar havuzlanır."""

    def pool(is_video: bool, part: str) -> np.ndarray:
        chunks = []
        for cam, image in views:
            if cam.view.startswith("video_") != is_video:
                continue
            mask = getattr(masks.get(cam.view), part, None)
            if mask is not None and mask.shape == image.shape[:2] and mask.any():
                chunks.append(mask_samples(image, mask))
        return np.concatenate(chunks) if chunks else np.zeros((0, 3), np.uint8)

    if not any(c.view.startswith("video_") for c, _ in views):
        return views, None
    curve = fit_tone_curve(
        pool(True, "face_skin"), pool(False, "face_skin"), pool(True, "hair"), pool(False, "hair")
    )
    if curve.is_identity:
        return views, None
    matched = [(cam, apply_tone(img, curve) if cam.view.startswith("video_") else img) for cam, img in views]
    log.info(
        "video ton eşleme: L %s → %s, a×%.2f, b×%.2f (%d kare)",
        curve.l_in,
        curve.l_out,
        curve.a_scale,
        curve.b_scale,
        sum(c.view.startswith("video_") for c, _ in views),
    )
    return matched, curve


# ---------------------------------------------------------------- FLAME bölge kuralları (blending öncesi)

NOSTRIL_RING_AO_MAX = 0.3  # cep gölgesinin taban rengi: burun deliği çevresinde açık (AO < 0,3) görülen cilt
NOSTRIL_MIN_SHADE = 0.06
# Delik içi rengi (10 Aralık): yalnız örtmeyle cep derinin %26–66'sı kadar kararıyordu (L* ~25–40), fotoğrafta delik
# içi L* 3–14. Gri cep dolgusunun yanında fotoğrafın kayık izdüşümle kenara boyanan koyu deliği ayrı bir hilal
# gibi kalıyordu. Cebin çevresinde görülen texel'lerin en koyu NOSTRIL_HOLE_PCT'si fotoğraftaki deliğin rengidir;
# cep, örtme NOSTRIL_HOLE_AO aralığında deriden bu renge geçer. Örtmeyle bulunan renk daha koyuysa o kalır
# (fotoğrafta delik görünmüyorsa davranış eskisi gibi).
NOSTRIL_HOLE_PCT = 5
NOSTRIL_HOLE_NEAR_M = 0.004
NOSTRIL_HOLE_AO = (0.45, 0.75)
NOSTRIL_HOLE_MIN_SAMPLES = 50
FILL_FAR_M = 0.005  # en yakın görülen texel'e bundan uzak boşluklar bölgenin medyan rengine yaklaşır


@dataclass
class _TexelRegions:
    cavity: np.ndarray  # (M,) [0, 1] burun deliği iç cebi ağırlığı
    ao: np.ndarray  # (M,) ortam örtmesi (yalnız burun altı adaylarında hesaplı, diğerleri 0)
    eyeball: np.ndarray  # (M,) bool: göz küresi bileşenleri
    eye_skin: np.ndarray  # (M,) bool: göz kutusundaki baş texel'leri (kapak, kapak kıvrımı)
    # Fotoğraflardan seçilen burun deliği açıklığının rengi (nostril.py); None → eski kural (örtme + çevre)
    hole_rgb: np.ndarray | None = None


def _flame_texel_regions(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    raster: Any,
    points: np.ndarray,
    vis: Visibility,
    views: list[tuple[Camera, np.ndarray]] | None = None,
) -> _TexelRegions:
    """views: burun deliği açıklığının seçildiği görünümler (nostril.py). Yoksa ya da kanıt yetersizse cep eski
    sabit örtme eşiğiyle seçilir."""
    cav_v, ao_v = flame_nostril_cavity(vertices, normals, vis)
    hole_rgb = None
    if views:
        try:
            opening = fit_nostril_opening(vertices, faces, ao_v, views, vis)
        except Exception:  # isteğe bağlı: eski eşik kalır
            log.exception("burun deliği açıklığı fotoğraflardan seçilemedi; varsayılan eşik")
            opening = None
        if opening is not None:
            cav_v = opening.weight(np.asarray(vertices)[:, 0])
            hole_rgb = opening.hole_rgb

    def rows(tri: np.ndarray, bary: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, ...]:
        corners, bary = faces[tri], bary.astype(np.float32)
        eyeball = (corners >= FLAME_HEAD_VERTEX_COUNT).all(axis=1)
        cavity, ao = (np.einsum("mk,mk->m", bary, x[corners]).astype(np.float32) for x in (cav_v, ao_v))
        return cavity, ao, eyeball, (flame_eye_region(points) > 0.5) & ~eyeball

    return _TexelRegions(*rowwise(rows, raster.tri_id, raster.bary, points), hole_rgb=hole_rgb)


def _apply_region_validity(
    w: np.ndarray, px: np.ndarray, cam: Camera, regions: _TexelRegions, aperture: np.ndarray | None
) -> np.ndarray:
    """Geçersiz örnekleri blending'den önce ayıklar (ağırlık 0).

    - Burun deliği iç cebi hiçbir görünümden örneklenmez: fotoğraf cebin içini göstermez, 1-2 mm kayan izdüşüm
      kanat kenarının cildini cebe taşır (pembe halka). Cep rengi `_fill_flame_regions`'ta örtmeden gelir.
    - Göz açıklığı maskesi varsa göz küresi yalnız açıklığın içinden, göz kutusundaki kapak cildi yalnız dışından
      örnekler: küreye cilt/kirpik, kapağa sklera taşmaz (üst kapakta çift çizgi).
    """
    w = (w * (1.0 - regions.cavity)).astype(np.float32)
    if aperture is None or aperture.shape != (cam.height, cam.width):
        return w
    import cv2

    k = np.ones((2 * EYE_MASK_MARGIN_PX + 1, 2 * EYE_MASK_MARGIN_PX + 1), np.uint8)
    inner, outer = cv2.erode(aperture, k), cv2.dilate(aperture, k)
    sel = np.flatnonzero((regions.eyeball | regions.eye_skin) & (w > 0))
    if len(sel):
        xi = np.clip(np.round(px[sel, 0]).astype(np.int64), 0, cam.width - 1)
        yi = np.clip(np.round(px[sel, 1]).astype(np.int64), 0, cam.height - 1)
        keep = np.where(regions.eyeball[sel], inner[yi, xi], 1 - outer[yi, xi]).astype(np.float32)
        w[sel] *= keep
    return w


def _nearest_fill(
    texel_color: np.ndarray,
    covered: np.ndarray,
    points: np.ndarray,
    target: np.ndarray,
    source: np.ndarray,
    far_m: float = FILL_FAR_M,
    bright_far: bool = False,
) -> None:
    """Hedef bölgenin görülmeyen texel'lerini aynı bölgenin görülen texel'lerinden (3B en yakın 8) doldurur;
    far_m'den uzak boşluklar bölgenin medyan rengine yaklaşır (UV komşusu başka bölge rengi taşımaz).
    bright_far: uzak renk, görülenlerin parlak üst %30'unun medyanı (göz küresinde sklera)."""
    tgt = np.flatnonzero(target & ~covered)
    src = np.flatnonzero(source & covered)
    if len(tgt) == 0 or len(src) < 30:
        return
    from scipy.spatial import cKDTree

    src = src[:: max(1, len(src) // 50_000)]
    d, nn = cKDTree(points[src]).query(points[tgt], k=min(8, len(src)), workers=-1)
    inv = 1.0 / np.maximum(d, 1e-5)
    near = (texel_color[src[nn]] * inv[..., None]).sum(axis=1) / inv.sum(axis=1, keepdims=True)
    src_col = texel_color[src]
    if bright_far:
        lum = src_col.mean(axis=1)
        src_col = src_col[lum >= np.percentile(lum, 70)]
    far = np.clip(d[:, 0] / far_m, 0.0, 1.0)[:, None]
    texel_color[tgt] = (1.0 - far) * near + far * np.median(src_col, axis=0)[None, :]
    covered[tgt] = True


def _luma(rgb: np.ndarray) -> np.ndarray:
    """sRGB değerlerinden parlaklık (Rec. 709 ağırlıkları); yalnız karşılaştırma için."""
    return rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _nostril_hole_color(
    texel_color: np.ndarray, covered: np.ndarray, cav: np.ndarray, points: np.ndarray
) -> np.ndarray | None:
    """Fotoğraftaki burun deliğinin rengi: cebin NOSTRIL_HOLE_NEAR_M çevresinde görülen, cep dışı texel'lerin en koyu
    NOSTRIL_HOLE_PCT'sinin medyanı. Yeterli örnek yoksa None."""
    from scipy.spatial import cKDTree

    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    box = covered & ~cav & (np.abs(x) < 0.022) & (y > -0.034) & (y < 0.0) & (z > 0.035)
    cand = np.flatnonzero(box)
    src = np.flatnonzero(cav)
    if len(cand) < NOSTRIL_HOLE_MIN_SAMPLES or len(src) == 0:
        return None
    d, _ = cKDTree(points[src[:: max(1, len(src) // 20_000)]]).query(points[cand], workers=-1)
    near = cand[d < NOSTRIL_HOLE_NEAR_M]
    if len(near) < NOSTRIL_HOLE_MIN_SAMPLES:
        return None
    lum = _luma(texel_color[near])
    darkest = near[lum <= np.percentile(lum, NOSTRIL_HOLE_PCT)]
    return np.median(texel_color[darkest], axis=0).astype(np.float32)


def _fill_flame_regions(
    texel_color: np.ndarray,
    covered: np.ndarray,
    points: np.ndarray,
    regions: _TexelRegions,
    ear_mask: np.ndarray | None,
) -> np.ndarray:
    """Bölge kurallarıyla ayıklanan / hiç görülmeyen FLAME texel'lerini push_pull'dan önce bölge içinden doldurur.

    Burun cebi: burun deliği çevresi cildinin medyanı × (1 - ortam örtmesi). Fotoğraftaki karanlık delik albedo
    değil örtmedir; görüntüleyici örtme hesaplamadığından cilt renkli cep parlak pembe görünüyordu.
    """
    covered = covered.copy()
    cav = regions.cavity > 0
    if cav.any():
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        ring = (
            covered
            & ~cav
            & (regions.ao < NOSTRIL_RING_AO_MAX)
            & (np.abs(x) < 0.020)
            & (y > -0.026)
            & (y < -0.004)
            & (z > 0.040)
        )
        if ring.sum() >= 20:
            base = np.median(texel_color[ring], axis=0)
            # Örtme doğrusal ışığa uygulanır: sRGB → doğrusal, × (1 - AO), → sRGB
            shade_lin = np.clip(1.0 - regions.ao[cav], NOSTRIL_MIN_SHADE, 1.0)
            dark = base[None, :] * (shade_lin ** (1.0 / 2.2))[:, None]
            if regions.hole_rgb is not None:
                # Açıklık fotoğraflardan seçildi (nostril.py): cep deliğin kendisi, rengi fotoğraftaki deliğin
                # rengi. Örtmeyle bulunan renk daha koyuysa (çukurun dibi) o kalır.
                hole_all = np.broadcast_to(regions.hole_rgb.astype(np.float32), dark.shape)
                dark = np.where((_luma(hole_all) < _luma(dark))[:, None], hole_all, dark)
            elif (hole := _nostril_hole_color(texel_color, covered, cav, points)) is not None:
                lo, hi = NOSTRIL_HOLE_AO
                t = np.clip((regions.ao[cav] - lo) / (hi - lo), 0.0, 1.0)
                t = (t * t * (3.0 - 2.0 * t))[:, None]
                from_photo = (1.0 - t) * base[None, :] + t * hole[None, :]
                darker = _luma(from_photo) < _luma(dark)
                dark = np.where(darker[:, None], from_photo, dark)
            cw = regions.cavity[cav][:, None]
            prev = np.where(covered[cav][:, None], texel_color[cav], dark)
            texel_color[cav] = cw * dark + (1.0 - cw) * prev
            covered[cav] = True
    # Göz küresinin fotoğraftaki açıklık dışında kalan kısmı kapak derisinin rengini alır. FLAME'in nötr kapağı
    # fotoğraftakinden ~3 mm açık: önden görünen kürenin üst yarısının yalnız %20'si açıklıktan örneklenebiliyor.
    # Bu kısım skleraya boyanınca irisin üstünde beyaz şerit kalıyor, göz ürkek ve aşağı bakıyor görünüyordu.
    _nearest_fill(texel_color, covered, points, regions.eye_skin, regions.eye_skin)
    _nearest_fill(texel_color, covered, points, regions.eyeball, regions.eye_skin)
    if ear_mask is not None:
        _nearest_fill(texel_color, covered, points, ear_mask > 0.5, ear_mask > 0.3)
    return covered


NECK_Y = -0.060  # bunun altı boyun (kanonik FLAME, m); ense (z < NECK_BACK_Z) kafa arkası yedeğine kalır
NECK_BACK_Z = -0.030
NECK_SOURCE_MIN_PCT = 40  # kaynak: görülen boyun derisinin açık %60'ı (sakal, yaka gölgesi taşınmasın)
NECK_FAR_M = 0.015


def _fill_neck(texel_color: np.ndarray, covered: np.ndarray, points: np.ndarray) -> None:
    """Yedek: görülmeyen ön/yan boyun texel'lerini 3B'de en yakın görülen boyun derisinden doldurur. Asıl yol
    kafa arkası dolgusudur (hair_fill.py); bu yalnız onun doldurmadığı boyun texel'lerine uygulanır.

    Yaka ve gölgesi dokudan çıkınca (clothes_fade) boynun alt kısmı görülmez kalır. push_pull onu UV komşusundan
    doldurur; FLAME atlasında komşu ada alakasız bir yüzey olabildiği için boyunda koyu mor lekeler çıkıyordu."""
    y, z = points[:, 1], points[:, 2]
    neck = (y < NECK_Y) & (z > NECK_BACK_Z)
    seen = neck & covered
    if seen.sum() < 30 or not (neck & ~covered).any():
        return
    lum = texel_color[seen].mean(axis=1)
    bright = np.zeros_like(covered)
    bright[np.flatnonzero(seen)[lum >= np.percentile(lum, NECK_SOURCE_MIN_PCT)]] = True
    _nearest_fill(texel_color, covered, points, neck, bright, far_m=NECK_FAR_M)
