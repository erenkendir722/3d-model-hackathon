"""Saç katmanının dokusu, taramanın 4K karelerinden (Faz 2.8). Sahip: Eren.

Vertex rengi 3,6 mm'de bir noktaydı: saç telsiz, başlık gibi görünüyordu (fotoğraftaki 0,15–0,6 mm'lik ayrıntının
%8–13'ü). Fotoğraflar başın arkasını ve tepesini göstermez; video gösterir. Giriş noktası texture_hair:

1. Açılım (polar_atlas): katman, başın ortasından bakışta tek parça açılır (azimutal eşit uzaklıklı). Kafanın xatlas
   açılımı gibi parçalı değildir: saçta dikiş ve parçalar arasında renk karışması olmaz.
2. Kareler (choose_frames): her vertex'i dik, yakın ve net gören az sayıda kare. Bozulmaları giderilir, kafanın
   dokusundaki ağırlık (bakış⁴, örtme, baş maskesinin kenarı) ve baskınlıkla çok bantlı harmanlanır.
3. Kaba renk, bakıştan ve ışıktan bağımsız (level_tone). Harmanınki tek bir karenindir ve saç bakışa göre parlar.
   Hedef (hair_target), vertex'i dik gören karelerin ortancasından (coarse_color) çıkar: sık saç her yerde dipteki
   saçın rengindedir, ışıktan gelen açık-koyu dokuya girmez; arasından deri görünen seyrek saçta ortancanın ışığı
   çıkarılmış hâlidir. Saç çizgisinin dışındaki şeritte hedef, altındaki kafanın bitmiş dokusudur (head_colors):
   katmanın kenarı görünmez. İnce ayrıntı karelerinkidir.
4. Görülmeyen yer (mirror_fill): hiç ya da çok eğik görülen texel'e aynı halkanın (tepeden aynı uzaklık) görülen
   kenarından yansıtılmış ayrıntı. Saç tepeden çevreye aktığı için yönü tutar. Kaba rengi hedefindir.
5. Tellerin karşıtlığı her yerde aynı düzeye getirilir (even_detail): dik ve net görülen yer canlı, eğik ya da bulanık
   görülen yer düz kalıyor, komşu bölgeler farklı renkte görünüyordu.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from app.pipeline.parallel import IMAGE_ROWS, rowwise
from app.pipeline.scan.hair import (
    HairMesh,
    _scene,
    _smooth_on_surface,
    _smoothstep,
    _surface_distance,
    face_areas,
)
from app.pipeline.scan.views import ScanView, facing, in_threads, raw_pixels, sample_map
from app.pipeline.texture.projection import Camera, Visibility
from app.pipeline.texture.uv_raster import UVAtlas

log = logging.getLogger(__name__)

HeadTexture = tuple[np.ndarray, UVAtlas]  # kafanın bitmiş dokusu (S, S, 3) uint8 ve açılımı

# Dokunun boyu, kafanınkinin bu payı: 4096'da 3072, texel 0,12 mm (yüzde 0,13). 4096'da ölçülen ayrıntı ve renk aynı, süre
# 11 → 6 sn (Eren'in ikinci çekimi, 20 kare).
SIZE_SHARE = 0.75
ATLAS_RADIUS = 0.49  # açılımın yarıçapı (UV birimi)
UNFOLD_ROUNDS = 50  # ters dönen UV üçgenlerini komşu ortalamasıyla açma turu
# Kare seçimi. Bir karenin bir vertex'teki puanı: bakış² · √(FRAME_PIXEL_M / piksel boyu), en çok 1 · netlik. Kare,
# vertex'lerin ortalama puanını FRAME_MIN_GAIN artırdığı sürece eklenir. Eren'in iki taramasında 7 ve 17–19 kare.
FRAME_PIXEL_M = 1.3e-4
FRAME_MIN_GAIN = 0.004
FRAME_MAX = 24
FRAME_MIN_COS = 0.15
SHARPNESS_WINDOW = 8  # netlik, komşu karelerin medyanına göre (yakın çekim karesi doğal olarak daha ayrıntılıdır)
SHARPNESS_RANGE = (0.4, 1.2)
DOMINANCE_POWER = 6.0  # kafanın dokusundaki gibi (texture.VIEW_DOMINANCE_POWER)
MASK_ERODE_M = 0.7e-3  # baş maskesinin kenarı: arka plan rengi dokuya sızmasın
MASK_FEATHER_M = 2.4e-3
# Yansıtma: en iyi kareye bakışı bundan eğik texel görülmemiş sayılır (0,34: ~70°); geçiş MIRROR_BLEND_M.
MIRROR_MIN_COS = 0.34
MIRROR_BLEND_M = 4e-3
MIRROR_CROSS = 0.3  # iki yandan gelen yansımanın geçişi, boşluğun bu payında
MIRROR_RING_SHARE = 0.05  # halkanın kaynak olması için iyi görülen payı
WORK_SIZE = 1024  # kaba renk ve maske işlemlerinin doku boyu
# Kaba renk (coarse_color): vertex'i dik gören bütün karelerin (COARSE_COS: ağırlık 0 → 1) sınıf içinde COARSE_BLUR_M
# yayılımla ortalamasının ortancası. Harmandaki kaba renk tek bir karenindir ve bakışa göre değişir: aynı saç yandan
# bakınca parlar ya da kararır. Eren'in ikinci çekiminde tepeyi bütün kareler sıyırarak görüyordu (L* 45–57, dik görülen
# saç 17–20): modelde beyaz bir bölge. Toplam ağırlığı COARSE_MIN_FRAMES'e varmayan yer çevresinden dolar, dik görülen
# saça COARSE_FAR_M'den uzakta saçın medyanı olur (ilk çekimde videonun görebildiği son saç gölgedeydi).
COARSE_READ = 4  # kareler bu kadar küçük okunur
COARSE_BLUR_M = 3e-3
COARSE_COS = (0.4, 0.6)
COARSE_MIN_FRAMES = 1.5
# Eğik bakışın kayması: aynı vertex'i COARSE_FACE_COS'tan dik gören en az COARSE_FACE_FRAMES karenin ortancasına göre, bakış
# aralığı başına ortanca fark (en az COARSE_BIAS_MIN örnek). İlk çekimde ışık önden geliyordu, eğik görülen saç 10–12 L*
# koyuydu; ikincisinde fark en çok 2 L*.
COARSE_FACE_COS = 0.8
COARSE_FACE_FRAMES = 3
COARSE_BIAS_STEP = 0.1
COARSE_BIAS_MIN = 500
COARSE_FAR_M = 20e-3
# Dokunun kaba rengi: sınıf içinde LEVEL_BLUR_M yayılımla ortalama; hedefle farkı yüzeyde LEVEL_FIELD_M ile yumuşatılır.
# Saç çizgisinin LEVEL_LINE_M içinde karışık renk (seyrek saç, altındaki deri) içerinin düzeltmesini sürdürür.
LEVEL_BLUR_M = 4e-3
LEVEL_FIELD_M = 2e-3
LEVEL_LINE_M = (2e-3, 6e-3)
LEVEL_GAIN = (0.3, 3.0)
# Videodan fotoğrafa saç rengi: kanal başına tek doğru, eğimi TONE_SLOPE aralığında; en az PHOTO_MIN_VERTICES vertex'i
# fotoğraflar PHOTO_MIN_WEIGHT'ten iyi görüyorsa. Fotoğrafın ağırlığı bakış^PHOTO_POWER: tepeyi yalnız eğik gören ön ve
# 45° fotoğraflar da sayılsın (bakış⁴ ile tepeyi, onu 8–10 L* daha açık gösteren 90° fotoğraflar belirliyordu).
TONE_SLOPE = (0.6, 1.4)
PHOTO_POWER = 2.0
PHOTO_MIN_WEIGHT = 0.05
PHOTO_MIN_VERTICES = 50
# Hedef (hair_target): saç rengi çizgiden ROOT_DEEP_M içerideki saçın medyanı, deri rengi saç çizgisinin dışındaki şeridin
# SKIN_FIELD_M yayılımla ortalaması. İkisi arasındaki pay en olası olandır; rengin ikisine uymayan kısmı ışıktır,
# LIGHT_SIGMA'sı (L*, a*, b*): ışık parlaklığı çok, rengi az değiştirir. Eren'in iki çekiminde derindeki saçta parlaklık ile
# renk ilintisi 0,75–0,94 (yanlarda kısa saçın altından deri görünür), tepede deri payı 0 iken L* 3–36 arasındaydı:
# dokuda fotoğrafın ışığı kalıyor, önü siyah arkası gri görünüyordu. KEEP_FROM'dan (L*; a* ve b*) büyük fark ışık değildir
# (kır saç, boya): iki katından sonra olduğu gibi kalır.
ROOT_DEEP_M = 25e-3
ROOT_MIN_SHARE = 0.3  # saçın bu payından azı o kadar derindeyse en derin payı (kısa saç)
SKIN_FIELD_M = 30e-3
LIGHT_SIGMA = (8.0, 1.5, 1.5)
KEEP_FROM = (14.0, 6.0)
KEEP_FIELD_M = 10e-3
# Payı BARE_SPARSE'ın altındaki saç sıktır: hedefi kök rengidir, ışık orada ölçülür ve LIGHT_FIELD_M ile yayılır. Üstünde
# (çizgiye yakın, seyrek) ışığı çıkarılmış gerçek renk kalır. Karışımın kendisi orada geçişi yayıyordu: ikinci çekimde
# alnın çizgisinin 8–12 mm içinde L* 28–33, taramada 22–26 (saçın arasındaki deri gölgededir).
BARE_FIELD_M = 4e-3
BARE_SPARSE = (0.1, 0.3)
LIGHT_FIELD_M = 15e-3
LIGHT_PRIOR = 0.05  # yakında sık saç yoksa ışık 0'a iner
# Görülmeyen yerde deri payı, saçın görülen yerinde çizgiye aynı uzaklıktaki ortancadır (SHARE_STEP_M'lik dilimlerde).
# İlk çekimde ensenin saçı çizgiye kadar kök rengindeydi (L* 14–20), yanındaki görülen saç 31–38.
SHARE_STEP_M = 4e-3
SHARE_DEPTH_M = 60e-3
SHARE_MIN_VERTICES = 20
# Tellerin karşıtlığı (even_detail): L*'ın iki bandında (Gauss σ çiftleri) DETAIL_WINDOW_M penceredeki std, saçtaki
# ortancasına getirilir; deri görünen yerde karşıtlık doğal olarak büyüktür (DETAIL_SKIN). Eren'in iki çekiminde std
# bölgeden bölgeye 0,6–4,7 arasındaydı.
DETAIL_BANDS_M = ((0.0, 1e-3), (1e-3, 4e-3))
DETAIL_WINDOW_M = 5e-3
DETAIL_SKIN = 1.0
DETAIL_GAIN = (0.35, 3.0)
# Fotoğrafların kaba rengi (photo_colors): sınıf içinde TONE_BLUR_M; kulağın tonunda fark yüzeyde TONE_FIELD_M.
TONE_BLUR_M = 7e-3
TONE_FIELD_M = 12e-3
TONE_PIXEL_M = 8e-4  # fotoğraf bu piksel boyuna küçültülür
TONE_EDGE_M = 1e-3  # fotoğrafta saçın çevresindeki deri ve silüetin kenarındaki saç sayılmaz
TONE_LINE_M = 2e-3  # saç çizgisinin iki yanında bu kadar mesafede sınıf karışıktır


def polar_atlas(v: np.ndarray, f: np.ndarray) -> UVAtlas:
    """Açık yüzeyin tek parça açılımı: başın ortasından bakan küre yönü, yüzeyi saran koninin ekseni çevresinde azimutal
    eşit uzaklıklı. Ters dönen üçgenler (yüzeyin kendini örttüğü yer) komşu ortalamasıyla açılır."""
    from app.pipeline.scan.hair import _adjacency, _boundary_vertices

    v, f = np.asarray(v, np.float64), np.asarray(f, np.int64)
    low, high = v.min(axis=0), v.max(axis=0)
    center = 0.5 * (low + high)
    center[1] = low[1] + 0.35 * (high[1] - low[1])
    d = v - center
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    axis = (face_areas(v, f)[:, None] * d[f].mean(axis=1)).sum(axis=0)
    axis /= np.linalg.norm(axis)
    for _ in range(50):  # saran koninin ekseni: en uzaktaki yöne doğru küçük adımlar
        axis = axis + 0.03 * d[np.argmin(d @ axis)]
        axis /= np.linalg.norm(axis)
    e1 = np.cross([1.0, 0.0, 0.0], axis)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    theta = np.arccos(np.clip(d @ axis, -1.0, 1.0))
    phi = np.arctan2(d @ e2, d @ e1)
    r = ATLAS_RADIUS * theta / theta.max()
    uv = 0.5 + np.stack([r * np.cos(phi), -r * np.sin(phi)], axis=1)

    adj = _adjacency(f, len(v))
    adj.data[:] = 1.0
    deg = np.maximum(np.asarray(adj.sum(axis=1)).reshape(-1), 1.0)
    fixed = np.zeros(len(v), bool)
    fixed[_boundary_vertices(f)] = True
    sign = np.sign(np.median(_signed_uv_area(uv, f)))
    for _ in range(UNFOLD_ROUNDS):
        flipped = _signed_uv_area(uv, f) * sign <= 0
        if not flipped.any():
            break
        move = np.zeros(len(v), bool)
        move[f[flipped]] = True
        move &= ~fixed
        uv[move] = ((adj @ uv) / deg[:, None])[move]
    return UVAtlas(np.arange(len(v)), f, uv.astype(np.float32))


def _signed_uv_area(uv: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def frame_sharpness(work: Path) -> dict[str, float]:
    """Kare adı → komşularına göre netlik (frames.json; eski taramada yok: boş)."""
    path = Path(work) / "frames.json"
    if not path.exists():
        return {}
    frames = json.loads(path.read_text(encoding="utf-8")).get("frames", [])
    s = np.array([float(fr["sharpness"]) for fr in frames])
    k = SHARPNESS_WINDOW
    local = [np.median(s[max(0, i - k) : i + k + 1]) for i in range(len(s))]
    return {
        fr["file"]: float(np.clip(x / max(m, 1e-12), *SHARPNESS_RANGE))
        for fr, x, m in zip(frames, s, local, strict=True)
    }


def choose_frames(
    v: np.ndarray,
    f: np.ndarray,
    n: np.ndarray,
    views: Sequence[ScanView],
    vis: Visibility,
    sharpness: Mapping[str, float],
) -> list[ScanView]:
    """Yüzeyi birlikte en iyi gören kareler (açgözlü seçim), kazanç sırasında. Kazanç vertex'in alanıyla ağırlıklıdır."""
    area = _vertex_area(v, f)
    area /= area.sum()
    score = np.zeros((len(views), len(v)))
    for i, view in enumerate(views):
        cos = facing(view, v, n, vis, FRAME_MIN_COS)
        pixel = np.linalg.norm(view.cam.center - v, axis=1) / view.cam.K[0, 0]
        score[i] = cos**2 * np.sqrt(np.minimum(FRAME_PIXEL_M / pixel, 1.0)) * sharpness.get(view.name, 1.0)
    best = np.zeros(len(v))
    chosen: list[ScanView] = []
    while len(chosen) < min(FRAME_MAX, len(views)):
        gain = np.maximum(score - best, 0.0) @ area
        i = int(np.argmax(gain))
        if gain[i] < FRAME_MIN_GAIN:
            break
        chosen.append(views[i])
        best = np.maximum(best, score[i])
    return chosen


def bake_frames(
    hair: HairMesh, normals: np.ndarray, atlas: UVAtlas, size: int, frames: Sequence[ScanView], vis: Visibility
) -> tuple[np.ndarray, np.ndarray]:
    """Karelerden (S, S, 3) uint8 doku ve (S, S) float32 bakış (en iyi karenin kosinüsü; görülmeyen ve katmanın dışında
    kalan texel'de 0). Rengi olmayan texel'ler çevresinden dolar."""
    import cv2

    from app.pipeline.texture import _fill_atlas, dominate
    from app.pipeline.texture.gpu import texture_device
    from app.pipeline.texture.multiband import blend_views
    from app.pipeline.texture.projection import (
        NDOTV_POWER,
        foreground_mask_weight,
        texel_surface,
        view_weights,
    )

    assert hair.scan is not None
    work = Path(hair.scan[0])
    raster = atlas.raster(size)
    points, texel_n = texel_surface(hair.vertices, hair.faces, normals, raster.tri_id, raster.bary)
    maps: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
    for view in frames:  # kareler çoğunlukla tek kameradan: bozulma haritası bir kez kurulur
        key = view.cam.K.tobytes() + view.dist.tobytes()
        if key not in maps:
            shape = (view.cam.width, view.cam.height)
            maps[key] = cv2.initUndistortRectifyMap(
                view.cam.K, view.dist, None, view.cam.K, shape, cv2.CV_16SC2
            )

    def read(view: ScanView) -> tuple[np.ndarray, np.ndarray | None]:
        bgr = cv2.imread(str(work / "images" / view.name), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (view.cam.height, view.cam.width):
            raise RuntimeError(f"tarama karesi okunamadı: {view.name}")
        m1, m2 = maps[view.cam.K.tobytes() + view.dist.tobytes()]
        image = cv2.remap(bgr[..., ::-1], m1, m2, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.imread(str(work / "masks" / f"{view.name}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return image, None
        person = cv2.remap(mask, m1, m2, cv2.INTER_NEAREST) > 127
        pixel = view.pixel_m(hair.vertices)
        erode, feather = (max(1, round(x / pixel)) for x in (MASK_ERODE_M, MASK_FEATHER_M))
        return image, foreground_mask_weight(person, erode, feather)

    loaded = in_threads(read, frames)
    device = _device_texels(points, texel_n, texture_device())
    weights, pixels = [], []
    best = np.zeros(len(points), np.float32)
    for view, (_, person) in zip(frames, loaded, strict=True):
        w, px = view_weights(points, texel_n, view.cam, vis, fg_weight=person, device_texels=device)
        weights.append(w)
        pixels.append(px)
        np.maximum(best, w, out=best)
    pairs = [(view.cam, image) for view, (image, _) in zip(frames, loaded, strict=True)]
    color = blend_views(raster.texel_index, size, pairs, dominate(weights, DOMINANCE_POWER), pixels, {})
    if color is None:
        raise RuntimeError("saç dokusu harmanlanamadı")
    seen = best > 1e-6
    flat = np.zeros((size * size, 3), np.float32)
    covered = np.zeros(size * size, bool)
    flat[raster.texel_index[seen]], covered[raster.texel_index[seen]] = color[seen], True
    texture = _fill_atlas(flat.reshape(size, size, 3), covered.reshape(size, size))
    facing_map = np.zeros(size * size, np.float32)
    facing_map[raster.texel_index] = best ** (1.0 / NDOTV_POWER)
    return np.clip(np.round(texture), 0, 255).astype(np.uint8), facing_map.reshape(size, size)


def _device_texels(points: np.ndarray, normals: np.ndarray, device: Any) -> Any:
    if device is None:
        return None
    from app.pipeline.texture.projection_gpu import DeviceTexels

    try:
        return DeviceTexels(points, normals, None, None, device)
    except Exception:  # GPU belleği: ağırlıklar CPU'da
        log.warning("saç texel'leri GPU'ya alınamadı; ağırlıklar CPU'da", exc_info=True)
        return None


def _class_mean(lab: np.ndarray, mask: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 3) maskeli (0–1) Gauss ortalaması ve (H, W) maskenin yoğunluğu."""
    import cv2

    density = cv2.GaussianBlur(mask, (0, 0), sigma)
    total = cv2.GaussianBlur(lab * mask[..., None], (0, 0), sigma)
    return total / np.maximum(density, 1e-4)[..., None], density


def _vertex_map(x: np.ndarray, atlas: UVAtlas, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vertex alanı (N, 3) → (q, q, 3) float32 harita (q = WORK_SIZE; katmanın dışına taşırılmış) ve (q, q) katmanın
    texel'leri."""
    from app.pipeline.texture import _fill_atlas

    q = WORK_SIZE
    raster = atlas.raster(q)
    flat = np.zeros((q * q, 3), np.float32)
    inside = np.zeros(q * q, bool)
    flat[raster.texel_index] = np.einsum("mk,mkc->mc", raster.bary, x[np.asarray(f)[raster.tri_id]])
    inside[raster.texel_index] = True
    inside = inside.reshape(q, q)
    return _fill_atlas(flat.reshape(q, q, 3), inside).astype(np.float32), inside


def _shrink(x: np.ndarray) -> np.ndarray:
    """(S, S[, 3]) → çalışma boyu, float32."""
    import cv2

    return cv2.resize(x.astype(np.float32), (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_AREA)


def mirror_fill(
    texture: np.ndarray, quality: np.ndarray, inside: np.ndarray, low: np.ndarray | None, texel_m: float
) -> np.ndarray:
    """Az görülen texel'lere (quality < MIRROR_MIN_COS) aynı halkanın iki yanından yansıtılmış ayrıntı ve kaba renk.
    texture: (S, S, 3) uint8; inside: (q, q) katmanın texel'leri; low: (q, q, 3) sRGB kaba renk (level_tone; yoksa
    görülen yerden dolar). Halkada hiç görülen yer yoksa yalnız kaba renk."""
    import cv2

    from app.pipeline.texture import _fill_atlas

    size, q = texture.shape[0], WORK_SIZE
    step = size / q
    blend = MIRROR_BLEND_M / (texel_m * step)  # texel (çalışma boyunda)
    good = cv2.GaussianBlur(_shrink(quality >= MIRROR_MIN_COS), (0, 0), 0.5 * blend) > 0.5
    depth = cv2.distanceTransform(good.astype(np.uint8), cv2.DIST_L2, 5)
    trust = _smoothstep(depth / blend).astype(np.float32)  # 0: yansıma, 1: kendi görüntüsü
    known = good & inside
    if not (inside & (trust < 1.0)).any() or not known.any():
        return texture
    if low is None:
        mean = _class_mean(_shrink(texture), known.astype(np.float32), LEVEL_BLUR_M / (texel_m * step))[0]
        low = _fill_atlas(mean, known)
    low = low.astype(np.float32)

    # Halka × açı ızgarası: iyi görülen texel'lerin her açıya solundaki ve sağındaki en yakını
    rings, turns = q // 2, 4 * q
    r = (np.arange(rings) + 0.5) / rings * ATLAS_RADIUS * q
    a = (np.arange(turns) + 0.5) / turns * 2.0 * np.pi
    grid_x = (0.5 * q - 0.5 + r[:, None] * np.cos(a)[None]).astype(np.float32)
    grid_y = (0.5 * q - 0.5 - r[:, None] * np.sin(a)[None]).astype(np.float32)
    source = cv2.remap((depth >= blend).astype(np.uint8), grid_x, grid_y, cv2.INTER_NEAREST) > 0
    wide = np.tile(source, (1, 3))  # açı çevrimseldir
    at = np.arange(wide.shape[1])[None]
    none = np.iinfo(np.int32).max
    left = np.maximum.accumulate(np.where(wide, at, -none), axis=1)
    right = np.minimum.accumulate(np.where(wide, at, none)[:, ::-1], axis=1)[:, ::-1]
    run_start = np.maximum.accumulate(np.where(wide, -1, at), axis=1) + 1  # iyi parçanın ilk açısı
    run_end = np.minimum.accumulate(np.where(wide, none, at)[:, ::-1], axis=1)[:, ::-1] - 1

    # Hiç görülen yeri olmayan halka (çekilmemiş tepe) en yakın kaynaklı halkanın öte yanına yansır
    enough = np.flatnonzero(source.mean(axis=1) >= MIRROR_RING_SHARE)
    if not len(enough):
        enough = np.flatnonzero(source.any(axis=1))
    every = np.arange(rings)
    border = enough[np.argmin(np.abs(every[:, None] - enough[None]), axis=1)] if len(enough) else every
    across = np.clip(2 * border - every, 0, rings - 1)
    use_ring = np.where(np.isin(across, enough), across, border)

    todo = (inside & (trust < 1.0)).astype(np.uint8)
    ys, xs = np.nonzero(cv2.resize(todo, (size, size), interpolation=cv2.INTER_NEAREST))
    x, y = (xs + 0.5) / size - 0.5, 0.5 - (ys + 0.5) / size
    radius = np.hypot(x, y)
    ring = np.minimum((radius / ATLAS_RADIUS * rings).astype(np.int64), rings - 1)
    radius = np.where(use_ring[ring] == ring, radius, (use_ring[ring] + 0.5) / rings * ATLAS_RADIUS)
    ring = use_ring[ring]
    turn = np.mod(np.arctan2(y, x), 2.0 * np.pi) / (2.0 * np.pi) * turns - 0.5 + turns  # ortadaki kopya
    col = np.clip(np.round(turn).astype(np.int64), 0, wide.shape[1] - 1)
    lo, hi = left[ring, col].astype(np.float64), right[ring, col].astype(np.float64)
    ok = (lo >= 0) & (hi < wide.shape[1])
    detail = np.zeros((len(xs), 3), np.float32)
    share = _smoothstep(((turn - lo) / np.maximum(hi - lo, 1.0) - 0.5) / MIRROR_CROSS + 0.5)
    for edge, length, direction, weight in (
        (lo, lo - run_start[ring, np.clip(lo, 0, None).astype(np.int64)] + 1.0, -1.0, 1.0 - share),
        (hi, run_end[ring, np.clip(hi, None, wide.shape[1] - 1).astype(np.int64)] - hi + 1.0, 1.0, share),
    ):
        use = ok & (weight > 0)
        back = np.mod(np.abs(turn - edge)[use], 2.0 * length[use])  # dar parçada ileri geri yansır
        back = np.minimum(back, 2.0 * length[use] - back)
        angle = (edge[use] + direction * back + 0.5) / turns * 2.0 * np.pi
        px = np.stack([radius[use] * np.cos(angle), -radius[use] * np.sin(angle)], axis=1) + 0.5
        found = sample_map(texture.astype(np.float32), px * size - 0.5) - sample_map(low, px * q - 0.5)
        # iki bağımsız dokunun karışımı sönük kalmasın: ağırlıklar karelerinin toplamına bölünür
        norm = np.sqrt(weight[use] ** 2 + (1.0 - weight[use]) ** 2)
        detail[use] += (weight[use] / norm)[:, None].astype(np.float32) * found
    here = (np.stack([xs, ys], axis=1) + 0.5) / step - 0.5
    own = sample_map(trust, here)[:, None]
    fill = sample_map(low, here) + detail
    out = texture.copy()
    out[ys, xs] = np.clip(np.round(own * texture[ys, xs] + (1.0 - own) * fill), 0, 255).astype(np.uint8)
    return out


def photo_samples(
    v: np.ndarray,
    n: np.ndarray,
    views: Sequence[tuple[Camera, np.ndarray]],
    masks: Mapping[str, Any],
    vis: Visibility,
    name: str,
    power: float,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Fotoğraf başına (görünüm, vertex'ler (K,), kaba L*a*b* (K, 3), ağırlık (K,)): name sınıfının ('hair' ya da 'skin')
    rengi. Video kareleri (video_*) sayılmaz. Ağırlık bakış^power: dik gören fotoğraf baskındır."""
    import cv2

    out = []
    for cam, image in views:
        m = masks.get(cam.view)
        if m is None or cam.view.startswith("video_"):
            continue
        cos = facing(ScanView(cam, np.zeros(4)), v, n, vis, 0.2)
        idx = np.flatnonzero(cos)
        if len(idx) < 10:
            continue
        pixel = float(np.median(np.linalg.norm(cam.center - v[idx], axis=1)) / cam.K[0, 0])
        scale = min(1.0, pixel / TONE_PIXEL_M)
        hair, person, skin = (np.asarray(getattr(m, k), bool) for k in ("hair", "person", "face_skin"))
        if getattr(m, "body_skin", None) is not None:
            skin = skin | np.asarray(m.body_skin, bool)
        box = np.ones((2 * max(1, round(TONE_EDGE_M / pixel)) + 1,) * 2, np.uint8)
        skin = skin & (cv2.dilate(hair.astype(np.uint8), box) == 0)
        hair = hair & (cv2.erode(person.astype(np.uint8), box) > 0)

        def shrink(x: np.ndarray, s: float = scale) -> np.ndarray:
            return cv2.resize(x.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

        lab = cv2.cvtColor(shrink(image) / 255.0, cv2.COLOR_RGB2Lab)
        px = ((v[idx] @ cam.R.T + cam.t) @ cam.K.T).astype(np.float64)
        px = (px[:, :2] / px[:, 2:] + 0.5) * scale - 0.5
        mean, density = _class_mean(lab, shrink(hair if name == "hair" else skin), TONE_BLUR_M / pixel * scale)
        w = cos[idx] ** power * _smoothstep((sample_map(density, px) - 0.1) / 0.4)
        out.append((cam.view, idx, sample_map(mean, px).astype(np.float64), w))
    return out


def photo_colors(
    v: np.ndarray,
    n: np.ndarray,
    views: Sequence[tuple[Camera, np.ndarray]],
    masks: Mapping[str, Any],
    vis: Visibility,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Vertex başına name sınıfının fotoğraflardaki kaba L*a*b*'ı (N, 3) ve ağırlığı (N,) (photo_samples'ın ortalaması)."""
    total, weight = np.zeros((len(v), 3)), np.zeros(len(v))
    for _, idx, lab, w in photo_samples(v, n, views, masks, vis, name, 4.0):
        total[idx] += w[:, None] * lab
        weight[idx] += w
    return total / np.maximum(weight, 1e-9)[:, None], weight


def coarse_color(
    v: np.ndarray, n: np.ndarray, work: Path, views: Sequence[ScanView], vis: Visibility, curve: Any
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) L*a*b* ve (N,) toplam ağırlık (kare sayısı): vertex'i dik gören (COARSE_COS) bütün karelerdeki kaba rengin
    ağırlıklı ortancası, video ton eğrisi (curve) uygulanmış, eğik bakışın kayması düzeltilmiş. Hiçbir karenin dik
    görmediği vertex'te ikisi de 0."""
    import cv2

    from app.pipeline.texture.blending import apply_tone

    low, high = COARSE_COS

    def read(view: ScanView) -> tuple[np.ndarray, ...] | None:
        cos = facing(view, v, n, vis, low)
        at = np.flatnonzero(cos)
        if not len(at):
            return None
        bgr = cv2.imread(str(work / "images" / view.name), cv2.IMREAD_REDUCED_COLOR_4)
        if bgr is None:
            return None
        scale = bgr.shape[1] / view.cam.width
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        if curve is not None and not getattr(curve, "is_identity", True):
            rgb = apply_tone(rgb, curve)
        lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
        pixel = view.pixel_m(v[at]) / scale
        mask = cv2.imread(str(work / "masks" / f"{view.name}.png"), cv2.IMREAD_GRAYSCALE)
        head = np.ones(lab.shape[:2], np.float32)
        if mask is not None:  # silüet kenarında arka plan sayılmaz
            box = np.ones((2 * max(1, round(MASK_ERODE_M / pixel)) + 1,) * 2, np.uint8)
            small = cv2.resize(mask, lab.shape[1::-1], interpolation=cv2.INTER_AREA)
            head = cv2.erode((small > 250).astype(np.uint8), box).astype(np.float32)
        mean, density = _class_mean(lab, head, COARSE_BLUR_M / pixel)
        px = (raw_pixels(v[at], view) + 0.5) * scale - 0.5
        weight = _smoothstep((cos[at] - low) / (high - low)) * _smoothstep((sample_map(density, px) - 0.5) / 0.4)
        return at, sample_map(mean, px), weight, cos[at]

    found = [r for r in in_threads(read, views) if r is not None]
    if not len(found):
        return np.zeros((len(v), 3)), np.zeros(len(v))
    color = np.zeros((len(found), len(v), 3), np.float32)
    weight, cosine = (np.zeros((len(found), len(v)), np.float32) for _ in range(2))
    for k, (at, lab, w, cos) in enumerate(found):
        color[k, at], weight[k, at], cosine[k, at] = lab, w, cos
    face = np.where(cosine > COARSE_FACE_COS, weight, 0.0)
    known = (face > 0.5).sum(axis=0) >= COARSE_FACE_FRAMES
    if known.any():
        reference = _median_over_frames(color[:, known], face[:, known])
        ticks = np.arange(low, COARSE_FACE_COS - 1e-6, COARSE_BIAS_STEP)
        bias = np.zeros((len(ticks) + 1, 3))  # son satır: dik bakış, kayma yok
        for i, start in enumerate(ticks):
            here = (cosine[:, known] >= start) & (cosine[:, known] < start + COARSE_BIAS_STEP)
            here &= weight[:, known] > 0.1 * (start < high)
            if int(here.sum()) >= COARSE_BIAS_MIN:
                bias[i] = np.median((color[:, known] - reference)[here], axis=0)
        centers = np.append(ticks, COARSE_FACE_COS) + 0.5 * COARSE_BIAS_STEP
        for c in range(3):
            color[..., c] -= np.interp(cosine, centers, bias[:, c]).astype(np.float32)
        log.info("saçın eğik bakıştaki L* kayması: %s", np.round(bias[:, 0], 1).tolist())
    return _median_over_frames(color, weight), weight.sum(axis=0).astype(np.float64)


def _median_over_frames(color: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """(K, N, C) renk ve (K, N) ağırlık → (N, C) kanal başına ağırlıklı ortanca; ağırlıksız sütunda 0."""
    total = weight.sum(axis=0)
    out = np.zeros(color.shape[1:])
    for c in range(color.shape[2]):
        order = np.argsort(np.where(weight > 0, color[..., c], np.inf), axis=0)
        run = np.cumsum(np.take_along_axis(weight, order, axis=0), axis=0)
        middle = np.take_along_axis(order, np.argmax(run >= 0.5 * total, axis=0)[None], axis=0)
        out[:, c] = np.where(total > 0, np.take_along_axis(color[..., c], middle, axis=0)[0], 0.0)
    return out


def photo_line(x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """(C, 2) kanal başına y ≈ a + b·x (Cauchy ağırlıklı en küçük kareler), b TONE_SLOPE aralığında. Fotoğraftaki tekil
    parlamalar aykırıdır."""
    out = np.tile([0.0, 1.0], (x.shape[1], 1))
    for c in range(x.shape[1]):
        w = np.array(weight, np.float64)
        for _ in range(30):
            mx, my = (w @ x[:, c]) / w.sum(), (w @ y[:, c]) / w.sum()
            slope = (w * (x[:, c] - mx)) @ (y[:, c] - my) / max((w * (x[:, c] - mx)) @ (x[:, c] - mx), 1e-9)
            slope = float(np.clip(slope, *TONE_SLOPE))
            error = y[:, c] - my - slope * (x[:, c] - mx)
            spread = 1.4826 * float(np.median(np.abs(error))) + 1e-3
            w = weight / (1.0 + (error / (2.0 * spread)) ** 2)
        out[c] = my - slope * mx, slope
    return out


def head_colors(
    points: np.ndarray, vertices: np.ndarray, faces: np.ndarray, texture: np.ndarray, atlas: UVAtlas
) -> np.ndarray:
    """(N, 3) float32 sRGB 0–255: kafanın, noktaya en yakın yerindeki dokusu. atlas: kafanın açılımı (üçgen sırası
    faces'inki)."""
    import open3d as o3d

    ans = _scene(vertices, faces).compute_closest_points(o3d.core.Tensor(points.astype(np.float32)))
    uv = ans["primitive_uvs"].numpy()
    bary = np.stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
    corners = np.asarray(atlas.uvs)[np.asarray(atlas.faces)[ans["primitive_ids"].numpy().astype(np.int64)]]
    at = np.einsum("ij,ijk->ik", bary, corners)
    return sample_map(texture.astype(np.float32), at * texture.shape[0] - 0.5)


def hair_target(
    v: np.ndarray,
    f: np.ndarray,
    inside: np.ndarray,
    line: np.ndarray,
    color: np.ndarray,
    trust: np.ndarray,
    skin: np.ndarray | None = None,
    photos: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = (),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Saçın her vertex'teki hedef kaba rengi (N, 3) L*a*b*, görünen derinin payı (N,) [0, 1] ve rapor. Görülmeyen yer,
    saçın görülen yerinde çizgiye aynı uzaklıktaki geçişi alır (_usual_share).

    color, trust: coarse_color'ınki; inside: (N,) vertex'in saç payı [0, 1]; line: (N,) metre, saç çizgisine uzaklık
    (+ dışarıda); skin: (N, 3) L*a*b* altındaki kafanın rengi, yalnız çizginin dışında kullanılır (None: deri payı 0);
    photos: photo_samples'ın saç renkleri."""
    area = _vertex_area(v, f)
    good = (trust >= COARSE_MIN_FRAMES) & (inside > 0.5)
    if not good.any():
        raise RuntimeError("saçı dik gören tarama karesi yok")
    color = np.array(color, np.float64)
    info: dict[str, Any] = {"coarse_share": round(float(area[good].sum() / area[inside > 0.5].sum()), 3)}
    seen = [(idx[k], lab[k], w[k]) for _, idx, lab, w in photos for k in [good[idx] & (w > PHOTO_MIN_WEIGHT)]]
    if sum(len(idx) for idx, _, _ in seen) >= PHOTO_MIN_VERTICES:
        at = np.concatenate([idx for idx, _, _ in seen])
        fit = photo_line(
            color[at], np.concatenate([x for _, x, _ in seen]), np.concatenate([w * area[idx] for idx, _, w in seen])
        )
        color = fit[:, 0] + fit[:, 1] * color
        info["photo_line"] = np.round(fit, 2).tolist()
    depth = np.sort(-line[good])
    share = np.cumsum(area[good][np.argsort(-line[good])])
    deepest = depth[np.searchsorted(share, (1.0 - ROOT_MIN_SHARE) * share[-1])]
    deep = good & (-line >= min(ROOT_DEEP_M, deepest))
    root = np.array([_weighted_median(color[deep, c], area[deep]) for c in range(3)])
    info["root_lab"] = np.round(root, 1).tolist()
    weight = np.where(good, np.minimum(trust / (2.0 * COARSE_MIN_FRAMES), 1.0) * inside, 0.0)
    bare, toward = np.zeros(len(v)), np.zeros((len(v), 3))
    if skin is not None and (line > 0).any():
        beyond = line > 0
        typical = np.array([_weighted_median(skin[beyond, c], area[beyond]) for c in range(3)])
        near = np.where(beyond[:, None], skin, typical)
        toward = _smooth_on_surface(v, f, near, SKIN_FIELD_M, beyond + 1e-3) - root
        by_light = toward / np.square(LIGHT_SIGMA)
        bare = np.clip((by_light * (color - root)).sum(axis=1) / np.maximum((by_light * toward).sum(axis=1), 1e-9), 0, 1)
        bare = np.clip(_smooth_on_surface(v, f, bare, BARE_FIELD_M, weight + 1e-6), 0.0, 1.0)
    mix = root + bare[:, None] * toward
    rest = color - mix
    size = np.stack([np.abs(rest[:, 0]), *[np.hypot(rest[:, 1], rest[:, 2])] * 2], axis=1)
    limit = np.array([KEEP_FROM[0], KEEP_FROM[1], KEEP_FROM[1]])
    kept = rest * np.clip(size / limit - 1.0, 0.0, 1.0)  # kır saç, boya

    def sparse(share: np.ndarray) -> np.ndarray:
        """0: sık saç, 1: arasından deri görünen saç."""
        return _smoothstep((share - BARE_SPARSE[0]) / (BARE_SPARSE[1] - BARE_SPARSE[0]))[:, None]

    dense = weight * (1.0 - sparse(bare)[:, 0])
    light = (rest - kept) * (dense / (dense + LIGHT_PRIOR))[:, None]
    light = _smooth_on_surface(v, f, light, LIGHT_FIELD_M, dense + LIGHT_PRIOR)
    real = mix + weight[:, None] * (rest - kept - light)  # az görülen yerde karışım
    out = root + sparse(bare) * (real - root) + _smooth_on_surface(v, f, kept, KEEP_FIELD_M, weight + 1e-6)
    info["bare_share"] = round(float(np.average(bare[good], weights=area[good])), 3)
    far = _smoothstep(_surface_distance(v, f, np.flatnonzero(good), 2.0 * COARSE_FAR_M) / COARSE_FAR_M)
    if far.any():
        usual = _usual_share(-line, bare, area, good)
        out += far[:, None] * (root + sparse(usual) * usual[:, None] * toward - out)
        bare += far * (usual - bare)
    return out, bare, info


def _usual_share(depth: np.ndarray, bare: np.ndarray, area: np.ndarray, good: np.ndarray) -> np.ndarray:
    """(N,) görülen saçta (good) çizgiden aynı derinlikteki (metre) deri payının ortancası."""
    step = np.floor(np.clip(depth, 0.0, SHARE_DEPTH_M) / SHARE_STEP_M).astype(np.int64)
    at, share = [], []
    for i in range(step.max() + 1):
        here = good & (step == i)
        if here.sum() >= SHARE_MIN_VERTICES:
            at.append((i + 0.5) * SHARE_STEP_M)
            share.append(_weighted_median(bare[here], area[here]))
    return np.interp(depth, at, share) if at else np.zeros(len(depth))


def level_tone(
    texture: np.ndarray,
    quality: np.ndarray,
    hair: HairMesh,
    atlas: UVAtlas,
    hair_share: np.ndarray,
    texel_m: float,
    target: np.ndarray,
    skin: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dokunun kaba rengini hedefe getirir: saçta target (N, 3) L*a*b* (hair_target), saç çizgisinin dışında skin (q, q, 3)
    sRGB, altındaki kafanın dokusu (yoksa oranın rengi değişmez). Parlaklık çarpanla değişir (L* + 16: doğrusal ışıkta
    kazanç), ayrıntının karşıtlığı onunla ölçeklenir. Dönen: uint8 doku ve (q, q, 3) sRGB kaba hedef."""
    import cv2

    from app.pipeline.texture import _fill_atlas

    size, q = texture.shape[0], WORK_SIZE
    v, f = hair.vertices.astype(np.float64), hair.faces
    share_map, inside = _vertex_map(np.repeat(hair_share[:, None], 3, axis=1), atlas, f)
    share_map = share_map[..., 0]
    seen = _shrink(quality > 0) * inside
    lab = cv2.cvtColor(_shrink(texture) / 255.0, cv2.COLOR_RGB2Lab)
    at, blur = atlas.uvs * q - 0.5, LEVEL_BLUR_M / (texel_m * size / q)
    line = np.zeros(len(v)) if hair.line_distance is None else np.asarray(hair.line_distance, np.float64)

    def change(own: np.ndarray, goal: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Vertex başına (L* + 16) çarpanı, a* ve b* farkı."""
        gain = (goal[:, 0] + 16.0) / (np.maximum(own[:, 0], 0.0) + 16.0)
        diff = np.stack([np.clip(gain, *LEVEL_GAIN), goal[:, 1] - own[:, 1], goal[:, 2] - own[:, 2]], axis=1)
        return _smooth_on_surface(v, f, diff, LEVEL_FIELD_M, weight + 1e-5)

    own, density = _class_mean(lab, (seen * (share_map > 0.8)).astype(np.float32), blur)
    deep = _smoothstep((-line - LEVEL_LINE_M[0]) / (LEVEL_LINE_M[1] - LEVEL_LINE_M[0]))
    deep = np.maximum(deep, 0.02 * (hair_share > 0.8)) * _smoothstep((sample_map(density, at) - 0.05) / 0.3)
    hair_change = change(sample_map(own, at), target, deep)
    skin_change = np.tile([1.0, 0.0, 0.0], (len(v), 1))
    coarse = _vertex_map(target, atlas, f)[0]
    if skin is not None:
        member = (inside & (share_map < 0.2)).astype(np.float32)
        head_lab, head_density = _class_mean(cv2.cvtColor(skin / 255.0, cv2.COLOR_RGB2Lab), member, blur)
        own, density = _class_mean(lab, member * seen, blur)
        weight = _smoothstep((sample_map(density, at) - 0.05) / 0.3)
        skin_change = change(sample_map(own, at), sample_map(head_lab, at), weight)
        skin_map = _fill_atlas(head_lab, head_density > 0.05)
        coarse = share_map[..., None] * coarse + (1.0 - share_map[..., None]) * skin_map
    field, _ = _vertex_map(hair_share[:, None] * hair_change + (1.0 - hair_share[:, None]) * skin_change, atlas, f)
    field = cv2.resize(field, (size, size), interpolation=cv2.INTER_LINEAR)

    def leveled(texture: np.ndarray, field: np.ndarray) -> np.ndarray:
        full = cv2.cvtColor(texture.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
        full[..., 0] = np.clip((full[..., 0] + 16.0) * field[..., 0] - 16.0, 0.0, 100.0)
        full[..., 1:] += field[..., 1:]
        return _to_bytes(cv2.cvtColor(full, cv2.COLOR_Lab2RGB))

    low = np.clip(cv2.cvtColor(coarse.astype(np.float32), cv2.COLOR_Lab2RGB) * 255.0, 0.0, 255.0)
    return rowwise(leveled, texture, field, block=IMAGE_ROWS), low


def even_detail(
    texture: np.ndarray, hair_map: np.ndarray, bare_map: np.ndarray, texel_m: float, low: np.ndarray
) -> np.ndarray:
    """Tellerin parlaklık karşıtlığını (DETAIL_BANDS_M) bütün saçta aynı düzeye getirir. texture: (S, S, 3) uint8;
    hair_map, bare_map: (q, q) saçın ve görünen derinin payı; low: (q, q, 3) sRGB kaba renk (level_tone). Karşıtlık onun
    üstünde kalandır: saç çizgisinin koyudan açığa geçişi tel sayılıp düzleşmesin. Saç çizgisinin dışı değişmez."""
    import cv2

    size, q = texture.shape[0], WORK_SIZE
    small = texel_m * size / q  # çalışma boyunun texel'i
    member = hair_map > 0.8
    if not member.any():
        return texture
    lab = rowwise(
        lambda rows: cv2.cvtColor(rows.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab), texture, block=IMAGE_ROWS
    )
    coarse = cv2.cvtColor(low.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[..., 0]
    light = lab[..., 0] - cv2.resize(coarse, (size, size), interpolation=cv2.INTER_LINEAR)

    @cache  # iki bandın ortak sınırı bir kez bulanıklaştırılır
    def blur(sigma: float) -> np.ndarray:
        if sigma <= 0:
            return light
        if sigma < 4.0 * small:
            return cv2.GaussianBlur(light, (0, 0), sigma / texel_m)
        blurred = cv2.GaussianBlur(_shrink(light), (0, 0), sigma / small)
        return cv2.resize(blurred, (size, size), interpolation=cv2.INTER_LINEAR)

    out = lab[..., 0].copy()
    share = np.clip(hair_map, 0.0, 1.0).astype(np.float32)
    for near, wide in DETAIL_BANDS_M:
        band = blur(near) - blur(wide)
        power, density = (
            cv2.GaussianBlur(x, (0, 0), DETAIL_WINDOW_M / small) for x in (_shrink(band**2) * share, share)
        )
        std = np.sqrt(np.maximum(power, 0.0) / np.maximum(density, 1e-3))
        goal = float(np.median(std[member])) * (1.0 + DETAIL_SKIN * bare_map)
        gain = np.clip(goal / np.maximum(std, 1e-3), *DETAIL_GAIN)
        gain = 1.0 + share * (cv2.GaussianBlur(gain.astype(np.float32), (0, 0), 0.5 * DETAIL_WINDOW_M / small) - 1.0)
        out += (cv2.resize(gain, (size, size), interpolation=cv2.INTER_LINEAR) - 1.0) * band

    def merged(lab: np.ndarray, light: np.ndarray) -> np.ndarray:
        both = np.dstack([np.clip(light, 0.0, 100.0), lab[..., 1:]])
        return _to_bytes(cv2.cvtColor(both, cv2.COLOR_Lab2RGB))

    return rowwise(merged, lab, out, block=IMAGE_ROWS)


def _to_bytes(rgb: np.ndarray) -> np.ndarray:
    """[0, 1] kayan noktalı renk → uint8."""
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _vertex_area(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    return np.bincount(np.asarray(f).ravel(), np.repeat(face_areas(v, f), 3), len(v)) / 3.0


def _weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    order = np.argsort(x)
    total = np.cumsum(w[order])
    return float(x[order][np.searchsorted(total, 0.5 * total[-1])])


def texture_hair(
    hair: HairMesh,
    head_vertices: np.ndarray,
    head_faces: np.ndarray,
    size: int,
    curve: Any = None,
    views: Sequence[tuple[Camera, np.ndarray]] = (),
    masks: Mapping[str, Any] | None = None,
    head_texture: HeadTexture | None | Callable[[], HeadTexture | None] = None,
) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    """Katmanın UV'leri (N, 2), dokusu (JPEG) ve rapor. head_vertices: katmanın altındaki (kaymış) kafa. size: kafanın
    doku boyu. curve: kafanın video ton eğrisi (BakeResult.video_tone). views, masks: işin fotoğrafları ve maskeleri;
    yoksa saç video tonunda kalır. head_texture: kafanın bitmiş dokusu ve açılımı ya da onu bekleyip veren fonksiyon
    (iki doku yan yana hazırlanır, karelerin işi onu beklemez); saç çizgisinin dışındaki şerit onun rengini alır. Tarama
    kareleri okunamazsa istisna."""
    import cv2

    from app.pipeline.export import vertex_normals
    from app.pipeline.texture.blending import apply_tone, to_jpeg

    if hair.scan is None:
        raise ValueError("saç katmanının tarama kareleri yok")
    size = round(SIZE_SHARE * size)
    t0 = time.perf_counter()
    marks: dict[str, float] = {}

    def lap(name: str) -> None:
        marks[name] = round(time.perf_counter() - t0 - sum(marks.values()), 2)

    work, scan = hair.scan
    v, f = hair.vertices.astype(np.float64), np.asarray(hair.faces, np.int64)
    n = vertex_normals(v, f)
    head_v = np.asarray(head_vertices, np.float64)
    both_f = np.concatenate([np.asarray(head_faces, np.int64), f + len(head_v)])
    vis = Visibility(np.concatenate([head_v, v]), both_f)
    atlas = polar_atlas(v, f)
    frames = choose_frames(v, f, n.astype(np.float64), scan, vis, frame_sharpness(work))
    if not frames:
        raise RuntimeError("saç katmanını gören tarama karesi yok")
    lap("choose")
    texture, quality = bake_frames(hair, n, atlas, size, frames, vis)
    texels = atlas.raster(size).texel_index
    texel_m = float(np.sqrt(face_areas(v, f).sum() / max(len(texels), 1)))
    lap("bake")
    line = np.full(len(v), -1.0) if hair.line_distance is None else np.asarray(hair.line_distance, np.float64)
    share = 1.0 - _smoothstep(0.5 * line / TONE_LINE_M + 0.5)  # saç payı: çizgide 0,5
    if curve is not None and not getattr(curve, "is_identity", True):
        texture = apply_tone(texture, curve)
    share_map, inside = _vertex_map(np.repeat(share[:, None], 3, axis=1), atlas, f)
    lap("maps")
    info: dict[str, Any] = {}
    low = bare = measured = None
    try:
        normals = n.astype(np.float64)
        photos = photo_samples(v, normals, views, masks, vis, "hair", PHOTO_POWER) if masks else []
        measured = coarse_color(v, normals, Path(work), scan, vis, curve)
    except Exception:
        log.exception("saç dokusunun kaba rengi ölçülemedi; karelerin rengi kalıyor")
    lap("coarse")
    if callable(head_texture):
        head_texture = head_texture()
        lap("wait")
    try:
        if measured is None:
            raise RuntimeError("ölçüsü yok")
        color, trust = measured
        skin = under = None
        if head_texture is not None:
            under = head_colors(v, head_v, head_faces, *head_texture)
            under = cv2.cvtColor(under[:, None] / 255.0, cv2.COLOR_RGB2Lab)[:, 0]
            work_raster = atlas.raster(WORK_SIZE)
            strip = np.flatnonzero(share_map[..., 0].reshape(-1)[work_raster.texel_index] < 0.5)
            points = np.einsum("mk,mkc->mc", work_raster.bary[strip], v[f[work_raster.tri_id[strip]]])
            flat = np.zeros((WORK_SIZE * WORK_SIZE, 3), np.float32)
            if len(strip):
                flat[work_raster.texel_index[strip]] = head_colors(points, head_v, head_faces, *head_texture)
            skin = flat.reshape(WORK_SIZE, WORK_SIZE, 3)
        target, bare, info = hair_target(v, f, share, line, color, trust, under, photos)
        texture, low = level_tone(texture, quality, hair, atlas, share, texel_m, target, skin)
    except Exception:
        log.exception("saç dokusunun kaba rengi düzenlenemedi; karelerin rengi kalıyor")
    lap("tone")
    texture = mirror_fill(texture, quality, inside, low, texel_m)
    lap("fill")
    if bare is not None and low is not None:
        bare_map = _vertex_map(np.repeat(bare[:, None], 3, axis=1), atlas, f)[0][..., 0]
        texture = even_detail(texture, share_map[..., 0] * inside, bare_map, texel_m, low)
    lap("detail")
    jpeg = to_jpeg(texture)
    lap("jpeg")
    info |= {
        "frames": len(frames),
        "texel_mm": round(texel_m * 1000.0, 3),
        "seen_share": round(float((quality.reshape(-1)[texels] >= MIRROR_MIN_COS).mean()), 3),
        "jpeg_kb": len(jpeg) // 1024,
        "seconds": marks,
    }
    return atlas.uvs, jpeg, info
