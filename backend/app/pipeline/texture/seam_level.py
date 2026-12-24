"""Dikiş düzleme: yüzün kaba tonu UV adası sınırında basamak yapmasın. Sahip: Eren.

Neden (22 Aralık; Eren, v1.1 için: "doku sanki biraz bozuluyor", burnun sol yan duvarında kenarı keskin, açık bir
yama): xatlas kafayı 132 UV adasına böler. Çok bantlı harmanlamanın kaba bantları (en kaba seviye ~8 mm) UV'de
bulanıklaşır; ada kenarında, yüzeyde komşu olmayan adaların rengi ve görünüm ağırlığı yüzün tonuna karışır. Yüzeyde
yan yana duran iki ada farklı bozulur ve aralarında keskin bir ton basamağı kalır. Set A'da yüzdeki 1069 mm UV
dikişinin 337 mm'sinde hiçbir görüntüde olmayan, 2 L*'dan büyük basamak vardı (burunda 141 mm'nin 74'ünde).
Texel başına ağırlıklı ortalamada komşu texel işe karışmaz, orada basamak yoktur.

Yöntem: ince ayrıntı çok bantlı sonuçta kalır, kaba ton başvurudan gelir.

    sonuç = çok bantlı + w · D(başvuru − çok bantlı)

- Başvuru (tone_reference): fotoğrafların texel başına ağırlıklı ortalaması. Video kareleri yalnız fotoğrafların
  görmediği yerde ve tonları fotoğraflara uydurularak girer: kareler fotoğraflardan açık ve mavi (Set A, video_1:
  +6,6 L*, b* −4,4). Yedi kare olduğu gibi ortalamaya girince burnun 318 mm²'si bütün fotoğraflardan hem açık hem mavi
  oluyordu (düzlemesiz 37 mm²).
- D: her UV adasının içinde ayrı yapılan maskeli Gauss düzleştirmesi. Başka adanın texel'i girmez. Yerel doğrusal
  kurulur: ada kenarında çekirdeğin yarısı boştur, düz ortalama farkın eğimini orada kaydırır ve basamağın bir kısmı
  kalırdı.
- İki geçiş (LEVEL_PASSES): önce bütün yüzde σ = 2 mm, sonra yalnız ada kenarının 1,5 mm yakınında σ = 0,5 mm. Orta
  bantların karışması kenarın yarım milimetresinde diktir, ilk geçiş onu yakalayamaz (kanat kenarında 4 mm boyunca
  ~5 L* kalıyordu; ikinci geçişten sonra burundaki en büyük yapay basamak 2 L*).
- w (face_weight): yüzde 1; yanak arkasında (kulak, yan saç) ve boyunda yumuşakça 0. Kulakta iki açı FLAME kulağına
  farklı oturur, ortalama orada çift görüntü yapar (kulak da düzlenince Set B kulak ΔE'si 9,72 → 9,97).
- Ölçüye girmeyen texel'ler: burun deliği cebi (kayık izdüşüm orada deriyle deliği karıştırır) ve ön kilit bölgesinde
  (göz, kaş, dudak) ön fotoğrafın görmediği yer. Kirpik dibini yalnız 45° görür; o texel'ler ölçüye girince tonları
  kapağa yayılıyordu (kapağın 1,5–3 mm'lik kuşağında ön fotoğraftan fark 1,1 L*, bu kuralla 0,3).

Hata olursa çağıran çok bantlı sonucu olduğu gibi kullanır (TEXTURE_DEGRADED).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

from app.pipeline.parallel import rowwise
from app.pipeline.texture.hair_fill import _smoothstep, _texel_spacing
from app.pipeline.texture.projection import FLAME_HEAD_VERTEX_COUNT, FLAME_VERTEX_COUNT, side_zone

if TYPE_CHECKING:
    from app.pipeline.texture.uv_raster import UVAtlas, UVRaster

log = logging.getLogger(__name__)

# Geçişler: (σ, ada kenarından erişim), metre; erişim None → adanın tamamı. İlk σ kaba tonun ölçeği: 1 mm'de ağırlıklı
# ortalamanın bulanıklığı da taşınmaya başlar, 3 mm'de kenardaki bozulmanın bir kısmı kalır (Set A, burunda 1 / 2 / 3
# mm: en büyük yapay basamak 1,6 / 2,2 / 2,5 L*; hiçbir görüntüde olmayan > 3 L* leke 15 / 13 / 13 mm²). İkinci geçişte
# σ 0,35–0,7 mm ve erişim 1–2 mm yakın sonuç verdi (en büyük basamak 1,9–2,9 L*).
LEVEL_PASSES: tuple[tuple[float, float | None], ...] = ((0.002, None), (0.0005, 0.0015))
FACE_NECK_Y = (-0.100, -0.085)  # çenenin altında düzeltme bu aralıkta 0 → 1 (FLAME çerçevesi, y, m)
LOCK_MIN = 0.5  # ön kilit bu değerin üstündeyse ölçü yalnız ön fotoğrafın gördüğü texel'lerden
LEVEL_REACH = 3.0  # Gauss çekirdeğinin yarıçapı (σ)
LEVEL_RIDGE = 0.15  # yerel doğrusal uydurmada eğimin sırtı (σ biriminde): ince adada eğim kararsız kalmasın
LEVEL_MIN_SUPPORT = 0.02  # çekirdeğin bu kadarından azı doluysa (cebin içi) düzeltme uygulanmaz
# Aynı anda düzlenen ada sayısı. Akışta OpenCV tek iş parçacığına ayarlı; adalar bağımsız, sonuç bit bit aynı
# (4096² atlasta adımın tamamı 4,9 → 3,0 sn; 8 işçiyle 2,8).
LEVEL_WORKERS = 4
FILTER_WORKERS = 8  # bir adanın süzgeçleri de yan yana: sürenin çoğu tek büyük adadadır (level_tone 1,7 → 0,8 sn)
# Başvuru: fotoğrafların toplam ağırlığı bu aralıkta arttıkça video karelerinin payı 1 → 0. Saç çizgisinde fotoğraflar
# eğik görür (ağırlık ~0,05); 0,02–0,1'de video oraya karışıyordu (alında fotoğraflardan açık alan 641 → 107 mm²).
PHOTO_ENOUGH = (0.005, 0.02)
# Video karesinin ton çarpanı (sRGB kanalı başına medyan oran), fotoğrafların ve karenin iyi gördüğü ortak yerden
GAIN_MIN_PHOTO = 0.1  # fotoğrafların toplam ağırlığı
GAIN_MIN_VIDEO = 0.1  # karenin en iyi gördüğü yerdeki ağırlığına göre
GAIN_MIN_COLOR = 20.0  # daha koyu piksellerde oran gürültülü
GAIN_MIN_AREA_M2 = 5e-5  # ortak alan daha küçükse kare olduğu gibi kalır
GAIN_RANGE = (0.5, 2.0)
GAIN_STRIDE = 4  # çarpan her dördüncü ortak texel'den ölçülür


def face_weight(vertices: np.ndarray) -> np.ndarray:
    """(V,) [0, 1]: düzlemenin uygulandığı yer. Yüzde 1; yanak arkasında (side_zone: kulak, yan saç, ense), boyunda ve
    göz kürelerinde 0."""
    v = np.asarray(vertices, np.float32)
    w = (1.0 - side_zone(v)) * _smoothstep(*FACE_NECK_Y, v[:, 1])
    w[FLAME_HEAD_VERTEX_COUNT:] = 0.0
    return w.astype(np.float32)


def uv_islands(faces: np.ndarray, n_vertices: int) -> np.ndarray:
    """(F,) yüzün UV adası. faces: atlas yüzleri; dikişte vertex'ler çoğaldığı için bağlı bileşen = ada."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    i = np.concatenate([faces[:, 0], faces[:, 1]])
    j = np.concatenate([faces[:, 1], faces[:, 2]])
    graph = coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(n_vertices, n_vertices))
    return connected_components(graph, directed=False)[1][faces[:, 0]]


def smooth_in_mask(
    values: np.ndarray,
    mask: np.ndarray,
    sigma: float,
    at: tuple[np.ndarray, np.ndarray] | None = None,
    run: Callable[..., Iterable[np.ndarray]] = map,
) -> tuple[np.ndarray, np.ndarray]:
    """Maskeli, yerel doğrusal Gauss düzleştirme: her pikselde yalnız maskedeki komşulara a + b·dx + c·dy uydurulur
    ve a döner. values (H, W, C), mask (H, W) 0/1, sigma piksel. Döner: düzleştirilmiş değerler ve destek
    (çekirdeğin maskede kalan payı, 0–1). Maskenin kenarında doğrusal bir alan bozulmadan geçer.
    at: (satır, sütun); verilirse sonuç yalnız bu K pikselde hesaplanır: (K, C) ve (K,). run: süzgeçleri çalıştıran
    map; bir havuzun map'i verilirse yan yana."""
    import cv2

    radius = max(1, int(np.ceil(LEVEL_REACH * sigma)))
    u = np.arange(-radius, radius + 1, dtype=np.float32) / np.float32(sigma)
    g0 = np.exp(-0.5 * u * u)
    g0 /= g0.sum()
    g1, g2 = g0 * u, g0 * u * u

    def conv(job: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        img, kx, ky = job
        # reshape: OpenCV tek kanallı görüntünün son eksenini düşürür
        out = cv2.sepFilter2D(img, cv2.CV_32F, kx, ky, borderType=cv2.BORDER_CONSTANT).reshape(img.shape)
        return out if at is None else out[at]

    m = mask.astype(np.float32)
    f = values.astype(np.float32) * m[..., None]
    one, linear = ((g0, g0), (g1, g0), (g0, g1)), ((g2, g0), (g0, g2), (g1, g1))
    jobs = [(f, *k) for k in one] + [(m, *k) for k in one + linear]  # ağır olanlar (üç kanal) önce
    t, tx, ty, s, sx, sy, sxx, syy, sxy = run(conv, jobs)
    ridge = LEVEL_RIDGE**2 * s
    sxx, syy = sxx + ridge, syy + ridge
    # 3×3 normal denklemin ilk satırının kofaktörleri: a = (t·c0 + tx·c1 + ty·c2) / det
    c0, c1, c2 = sxx * syy - sxy * sxy, sxy * sy - sx * syy, sx * sxy - sxx * sy
    det = np.maximum(s * c0 + sx * c1 + sy * c2, 1e-12)
    out = (t * c0[..., None] + tx * c1[..., None] + ty * c2[..., None]) / det[..., None]
    return out, s


def tone_reference(
    view_names: Sequence[str],
    weights: Sequence[np.ndarray],
    color_of: Callable[[int, np.ndarray], np.ndarray],
    measured: np.ndarray,
    min_texels: int,
) -> np.ndarray:
    """(K, 3) kaba tonun başvurusu: fotoğrafların ağırlıklı ortalaması; fotoğrafların görmediği yerde, tonu
    fotoğraflara uydurulmuş video kareleri. Hiç fotoğraf yoksa bütün görünümlerin ortalaması.

    weights: görünüm başına (K,) baskınlık öncesi ağırlık; color_of(i, k): i. görünümün k texel'lerindeki rengi;
    measured: ton çarpanının ölçüldüğü texel'ler (burun deliği cebi dışarıda); min_texels: çarpan için en az ortak
    texel sayısı."""
    acc = np.zeros((len(measured), 3), np.float32)
    total = np.zeros(len(measured), np.float32)

    def add(k: np.ndarray, color: np.ndarray, weight: np.ndarray) -> None:
        acc[k] += color * weight[:, None]
        total[k] += weight

    videos = [i for i, name in enumerate(view_names) if name.startswith("video_")]
    for i in range(len(view_names)):
        if i not in videos:
            k = np.flatnonzero(weights[i] > 0)
            add(k, color_of(i, k), weights[i][k])
    photo_w = total.copy()
    photo = acc / np.maximum(photo_w, 1e-9)[:, None]
    fade = 1.0 - _smoothstep(*PHOTO_ENOUGH, photo_w)
    shared = measured & (photo_w > GAIN_MIN_PHOTO)
    for i in videos:
        seen = np.flatnonzero(weights[i] > 0)
        if len(seen) == 0:
            continue
        k = seen[fade[seen] > 0]
        color = color_of(i, k)
        both = seen[::GAIN_STRIDE]
        both = both[shared[both] & (weights[i][both] > GAIN_MIN_VIDEO * weights[i][seen].max())]
        probe = color_of(i, both)
        bright = probe.min(axis=1) > GAIN_MIN_COLOR
        if bright.sum() * GAIN_STRIDE >= min_texels:
            gain = np.clip(np.median(photo[both[bright]] / probe[bright], axis=0), *GAIN_RANGE)
            color = np.minimum(color * gain.astype(np.float32), 255.0)
            log.debug("ton başvurusu: %s çarpanı %s", view_names[i], np.round(gain, 2).tolist())
        add(k, color, weights[i][k] * fade[k])
    return acc / np.maximum(total, 1e-9)[:, None]


def level_tone(
    blended: np.ndarray,
    reference: np.ndarray,
    known: np.ndarray,
    measured: np.ndarray,
    weight: np.ndarray,
    texel_index: np.ndarray,
    size: int,
    island: np.ndarray,
    texel_m: float,
) -> np.ndarray:
    """blended + weight · D(reference − blended), LEVEL_PASSES sırasıyla. Hepsi texel başına (K, …).

    known: görülen texel'ler (düzeltme bunlara uygulanır); measured: farkın ölçüldüğü texel'ler; island: texel'in UV
    adası; texel_m: texel aralığı (m). Ağırlığı 0 olan ya da görülmeyen texel'ler aynen kalır."""
    import cv2

    out = blended.copy()
    active = known & (weight > 0)
    rows, cols = np.divmod(texel_index, size)

    def level_island(k: np.ndarray) -> None:  # yalnız kendi texel'lerini okur ve yazar
        if not (active[k] & measured[k]).any():
            return
        r, c = rows[k] - rows[k].min(), cols[k] - cols[k].min()
        shape = (int(r.max()) + 1, int(c.max()) + 1)
        inside = np.zeros(shape, np.uint8)
        inside[r, c] = 1
        edge_m = cv2.distanceTransform(np.pad(inside, 1), cv2.DIST_L2, 5)[1:-1, 1:-1][r, c] * texel_m
        src = measured[k]
        mask = np.zeros(shape, np.float32)
        mask[r[src], c[src]] = 1.0
        for sigma_m, reach_m in LEVEL_PASSES:
            diff = np.zeros((*shape, 3), np.float32)
            diff[r[src], c[src]] = reference[k[src]] - out[k[src]]
            w = weight[k] if reach_m is None else weight[k] * (1.0 - _smoothstep(0.0, reach_m, edge_m))
            dst = np.flatnonzero(active[k] & (w > 0))
            smooth, support = smooth_in_mask(diff, mask, sigma_m / texel_m, at=(r[dst], c[dst]), run=filters.map)
            out[k[dst]] += (w[dst] * (support > LEVEL_MIN_SUPPORT))[:, None] * smooth

    order = np.argsort(island, kind="stable")
    islands = np.split(order, np.flatnonzero(np.diff(island[order])) + 1)
    with ThreadPoolExecutor(LEVEL_WORKERS) as pool, ThreadPoolExecutor(FILTER_WORKERS) as filters:
        list(pool.map(level_island, islands))
    if not np.isfinite(out[known]).all():
        raise FloatingPointError("dikiş düzlemede sonlu olmayan değer")
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def level_face(
    vertices: np.ndarray,
    faces: np.ndarray,
    atlas: UVAtlas,
    raster: UVRaster,
    points: np.ndarray,
    blended: np.ndarray,
    covered: np.ndarray,
    cavity: np.ndarray | None,
    front_lock: np.ndarray | None,
    view_names: Sequence[str],
    weights: Sequence[np.ndarray],
    color_of: Callable[[int, np.ndarray], np.ndarray],
) -> np.ndarray:
    """bake_texture'ın tek çağrısı: yüzde düzlenmiş texel rengi (M, 3). FLAME değilse blended aynen döner.

    blended, covered: çok bantlı harmanlamanın sonucu ve kapsaması; cavity: burun deliği cebi ağırlığı (M,) ya da
    None; front_lock: ön kilit (M,) ya da None; view_names, weights: görünüm adları ve (M,) baskınlık öncesi
    ağırlıkları; color_of(i, texels): i. görünümün seçilen texel'lerdeki rengi."""
    if len(vertices) != FLAME_VERTEX_COUNT:
        return blended
    vertex_weight = face_weight(vertices)
    sel = np.flatnonzero((vertex_weight > 0)[faces].any(axis=1)[raster.tri_id])
    if len(sel) == 0:
        return blended
    tri = raster.tri_id[sel]
    weight = rowwise(
        lambda k, t: np.einsum("mk,mk->m", raster.bary[k].astype(np.float32), vertex_weight[faces[t]]), sel, tri
    )
    known = covered[sel]
    measured = known if cavity is None else known & (cavity[sel] <= 0)
    if front_lock is not None and "front" in view_names:
        front_w = weights[view_names.index("front")]
        measured = measured & ((front_lock[sel] <= LOCK_MIN) | (front_w[sel] > 0))
    base = blended[sel]
    texel_m = _texel_spacing(tri, points[sel])
    reference = tone_reference(
        view_names,
        [w[sel] for w in weights],
        lambda i, k: color_of(i, sel[k]),
        measured & (weight > 0),
        int(GAIN_MIN_AREA_M2 / texel_m**2),
    )
    leveled = level_tone(
        base,
        reference,
        known,
        measured,
        weight,
        raster.texel_index[sel],
        raster.size,
        uv_islands(atlas.faces, len(atlas.uvs))[tri],
        texel_m,
    )
    some = np.flatnonzero(known & (weight > 0.5))[::16]
    if len(some):
        change = np.abs(leveled[some] - base[some]).max(axis=1)
        log.info(
            "yüzde dikiş düzleme: %d texel, renk değişimi (0–255) medyan %.1f, p99 %.1f",
            len(sel),
            *np.percentile(change, [50, 99]),
        )
    out = blended.copy()
    out[sel] = leveled
    return out
