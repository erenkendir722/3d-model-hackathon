"""Doku: fotoğrafların UV atlasına izdüşümü ve harmanlanması (F4). Sahip: Eren.

    uv_raster.py   UV atlası (xatlas ya da FLAME UV) + texel → üçgen + barycentric (bir kerelik)
    projection.py  texel 3D noktası/normali → her görünüme izdüşüm; görünürlük (Open3D RaycastingScene);
                   ağırlık = görünürlük × max(0, n·v)^k × kenar sönümü
    blending.py    v1 ağırlıklı ortalama, push-pull dolgu (padding dahil); v2 renk eşitleme (L*a*b*)
    multiband.py   v2 çok bantlı harmanlama (UV Laplacian piramidi; BURUN_TEXTURE_MULTIBAND), hata → v1

bake_texture(...) mesh'ten bağımsızdır: yer tutucu kafada da oturtulmuş FLAME'de de aynı çalışır.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.pipeline.export import vertex_normals
from app.pipeline.texture.blending import (
    ColorCorrection,
    apply_correction,
    color_correction,
    push_pull,
    sample,
    seed_flame_back_of_head,
    to_jpeg,
)
from app.pipeline.texture.multiband import blend_views
from app.pipeline.texture.projection import (
    EYE_MASK_MARGIN_PX,
    FLAME_HEAD_VERTEX_COUNT,
    FLAME_VERTEX_COUNT,
    Camera,
    Visibility,
    flame_ear_region,
    flame_eye_region,
    flame_front_lock,
    flame_nostril_cavity,
    foreground_mask_weight,
    texel_surface,
    view_weights,
)
from app.pipeline.texture.uv_raster import UVAtlas

log = logging.getLogger(__name__)


@dataclass
class BakeResult:
    jpeg: bytes
    coverage: dict[str, float]  # görünüm → ağırlık aldığı texel oranı
    unseen: float  # hiçbir görünümden görülmeyip dolguyla doldurulan texel oranı
    timings: dict[str, float] = field(default_factory=dict)
    corrections: dict[str, ColorCorrection] = field(default_factory=dict)  # yalnız eşitleme açıksa


# Eşitlemede örtüşme sayılması için iki tarafın da en az bu ağırlıkla görmesi gerekir (kenar/eğik texel'ler dışarıda).
OVERLAP_MIN_WEIGHT = 0.2


def off_front_deg(cam: Camera) -> float:
    """Kameranın bakış yönü ile ön görünüm (−Z'ye bakış) arasındaki açı. Ön = 0°, profil ≈ 90°."""
    forward = np.asarray(cam.R, np.float64)[2]  # kamera +z ekseni dünya çerçevesinde
    return float(np.degrees(np.arccos(np.clip(-forward[2] / max(np.linalg.norm(forward), 1e-12), -1.0, 1.0))))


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
) -> BakeResult:
    """equalize: görünümler önden yana sırayla işlenir; her biri, önceki görünümlerle örtüşen texel'lerde
    birikmiş renge L*a*b* ile uydurulur (ön görünüm referanstır). None → ayar (BURUN_TEXTURE_EQUALIZE).
    masks: görünüm → Masks; kişi maskesi kenar sönümü ve saç örnekleri (kafa arkası dolgusu) için.
    eye_masks: görünüm → (H, W) göz açıklığı maskesi (MediaPipe kapak konturu); FLAME'de göz küresi yalnız
    açıklık içinden, kapak yalnız açıklık dışından örnekler.
    multiband: v1 ağırlıklı ortalamanın yerine çok bantlı harmanlama (multiband.py); hata olursa v1 kalır.
    None → ayar (BURUN_TEXTURE_MULTIBAND)."""
    if equalize is None or multiband is None:
        from app.config import get_settings

        settings = get_settings()
        equalize = settings.texture_equalize if equalize is None else equalize
        multiband = settings.texture_multiband if multiband is None else multiband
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
    front_lock = flame_front_lock(points) if (is_flame and has_front) else None
    ear_mask = flame_ear_region(points) if is_flame else None
    regions: _TexelRegions | None = None
    if is_flame:
        try:
            regions = _flame_texel_regions(vertices, faces, normals, raster, points, vis)
        except Exception:  # bölge kuralı isteğe bağlı: doku onsuz da çıkar
            log.exception("doku bölge kuralları kurulamadı, atlanıyor")
    lap("setup")

    coverage: dict[str, float] = {}
    per_view_w: list[np.ndarray] = []
    per_view_px: list[np.ndarray] = []
    hair_samples: list[np.ndarray] = []

    for cam, image in views:
        m_obj = masks.get(cam.view) if masks else None
        fg_w = None
        if m_obj is not None and hasattr(m_obj, "person"):
            # Kıyafet pikselleri boyun altına sızmasın; saç ve yüz/boyun derisi korunsun
            fg_bool = m_obj.person
            if getattr(m_obj, "hair", None) is not None and m_obj.hair.shape == image.shape[:2]:
                h_pts = image[m_obj.hair]
                if len(h_pts) >= 100:
                    hair_samples.append(h_pts[:: max(1, len(h_pts) // 2000)].astype(np.float32))
            fg_w = foreground_mask_weight(fg_bool)
        w, px = view_weights(
            points, texel_n, cam, vis, fg_weight=fg_w, front_lock=front_lock, ear_mask=ear_mask
        )
        if regions is not None:
            try:
                w = _apply_region_validity(
                    w, px, cam, regions, eye_masks.get(cam.view) if eye_masks else None
                )
            except Exception:
                log.exception("bölge geçerliliği uygulanamadı (%s), atlanıyor", cam.view)
        per_view_w.append(w)
        per_view_px.append(px)
        coverage[cam.view] = round(float((w > 0).mean()), 3)
        lap(f"view_{cam.view}")

    # Kulak bölgesinde en dik gören tek görünüm baskın olsun (45° ile 90° üst üste binip çift kulak yapmasın)
    if ear_mask is not None and len(per_view_w) > 1:
        w_stack = np.stack(per_view_w, axis=0)  # (V, M)
        w_max = np.maximum(w_stack.max(axis=0, keepdims=True), 1e-8)
        dom = (w_stack / w_max) ** (4.0 * ear_mask[None, :])
        w_stack = w_stack * dom
        per_view_w = [w_stack[i] for i in range(len(views))]

    acc = np.zeros((len(points), 3), np.float32)
    wsum = np.zeros(len(points), np.float32)
    corrections: dict[str, ColorCorrection] = {}
    order = list(range(len(views)))
    if equalize:
        order.sort(key=lambda i: off_front_deg(views[i][0]))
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
    texel_color = np.zeros((len(points), 3), np.float32)
    texel_color[covered] = acc[covered] / wsum[covered, None]
    unseen = round(float(1 - covered.mean()), 3)
    lap("blend")
    if multiband and len(views) > 1:  # tek görünümde sonuç v1 ile aynıdır
        blended = blend_views(
            raster.texel_index, size, views, per_view_w, per_view_px, corrections, front_lock, v1=texel_color
        )
        if blended is not None:  # None: hata, v1 kalır (uyarı günlükte)
            texel_color[covered] = blended[covered]
        lap("multiband")
    if regions is not None:  # bölge dolgusu harmanlamadan sonra, kafa arkası dolgusundan önce
        try:
            covered = _fill_flame_regions(texel_color, covered, points, regions, ear_mask)
        except Exception:
            log.exception("doku bölge dolgusu yapılamadı, atlanıyor")
        lap("regions")

    if is_flame and masks is not None:
        texel_color, fill_covered = seed_flame_back_of_head(
            texel_color, covered, points, texel_n, hair_samples
        )
    else:
        fill_covered = covered

    flat = np.zeros((size * size, 3), np.float32)
    flat[raster.texel_index[fill_covered]] = texel_color[fill_covered]
    mask = np.zeros(size * size, bool)
    mask[raster.texel_index[fill_covered]] = True
    texture = push_pull(flat.reshape(size, size, 3), mask.reshape(size, size))
    lap("fill")
    jpeg = to_jpeg(texture)
    lap("encode")
    log.info("doku: %s px, kapsama %s, görülmeyen %.1f%%, süreler %s", size, coverage, unseen * 100, timings)
    if corrections:
        log.info(
            "renk eşitleme (L çarpanı, a, b): %s",
            {k: (c.l_gain, c.a_shift, c.b_shift) for k, c in corrections.items()},
        )
    return BakeResult(jpeg=jpeg, coverage=coverage, unseen=unseen, timings=timings, corrections=corrections)


# ---------------------------------------------------------------- FLAME bölge kuralları (blending öncesi)

NOSTRIL_RING_AO_MAX = 0.3  # cep gölgesinin taban rengi: burun deliği çevresinde açık (AO < 0,3) görülen cilt
NOSTRIL_MIN_SHADE = 0.06
FILL_FAR_M = 0.005  # en yakın görülen texel'e bundan uzak boşluklar bölgenin medyan rengine yaklaşır


@dataclass
class _TexelRegions:
    cavity: np.ndarray  # (M,) [0, 1] burun deliği iç cebi ağırlığı
    ao: np.ndarray  # (M,) ortam örtmesi (yalnız burun altı adaylarında hesaplı, diğerleri 0)
    eyeball: np.ndarray  # (M,) bool: göz küresi bileşenleri
    eye_skin: np.ndarray  # (M,) bool: göz kutusundaki baş texel'leri (kapak, kapak kıvrımı)


def _flame_texel_regions(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    raster: Any,
    points: np.ndarray,
    vis: Visibility,
) -> _TexelRegions:
    corners = faces[raster.tri_id]
    bary = raster.bary.astype(np.float32)
    cav_v, ao_v = flame_nostril_cavity(vertices, normals, vis)
    eyeball = (corners >= FLAME_HEAD_VERTEX_COUNT).all(axis=1)
    return _TexelRegions(
        cavity=np.einsum("mk,mk->m", bary, cav_v[corners]).astype(np.float32),
        ao=np.einsum("mk,mk->m", bary, ao_v[corners]).astype(np.float32),
        eyeball=eyeball,
        eye_skin=(flame_eye_region(points) > 0.5) & ~eyeball,
    )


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
            cw = regions.cavity[cav][:, None]
            prev = np.where(covered[cav][:, None], texel_color[cav], dark)
            texel_color[cav] = cw * dark + (1.0 - cw) * prev
            covered[cav] = True
    # Göz küresi: açıklığın dışında kalan (mesh kapağı fotoğraftakinden açık) kısım 1,5 mm'de skleraya döner
    _nearest_fill(
        texel_color, covered, points, regions.eyeball, regions.eyeball, far_m=0.0015, bright_far=True
    )
    _nearest_fill(texel_color, covered, points, regions.eye_skin, regions.eye_skin)
    if ear_mask is not None:
        _nearest_fill(texel_color, covered, points, ear_mask > 0.5, ear_mask > 0.3)
    return covered
