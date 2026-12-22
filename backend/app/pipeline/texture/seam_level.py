"""Dikiş düzleme: burnun kaba tonu UV adası sınırında basamak yapmasın. Sahip: Eren.

Neden (22 Aralık; Eren, v1.1 için: "doku sanki biraz bozuluyor", burnun sol yan duvarında kenarı keskin, açık bir
yama): xatlas burnu 16 UV adasına böler. Çok bantlı harmanlamanın kaba bantları (en kaba seviye ~8 mm) UV'de
bulanıklaşır; ada kenarında, yüzeyde komşu olmayan adaların rengi ve görünüm ağırlığı burnun tonuna karışır. Yüzeyde
yan yana duran iki ada farklı bozulur ve aralarında keskin bir ton basamağı kalır. Set A'da burundaki 141 mm UV
dikişinin 74 mm'sinde hiçbir görüntüde olmayan, 2 L*'dan büyük basamak vardı; en uzun beşi burnun sol yanındaydı.
Texel başına ağırlıklı ortalamada komşu texel işe karışmaz, orada basamak yoktur.

Yöntem: ince ayrıntı çok bantlı sonuçta kalır, kaba ton başvurudan gelir.

    sonuç = çok bantlı + w · D(başvuru − çok bantlı)

- Başvuru (tone_reference): fotoğrafların texel başına ağırlıklı ortalaması. Video kareleri yalnız fotoğrafların
  görmediği yerde ve tonları fotoğraflara uydurularak girer: kareler fotoğraflardan açık ve mavi (Set A, video_1:
  +6,6 L*, b* −4,4). Yedi kare olduğu gibi ortalamaya girince burnun 318 mm²'si bütün fotoğraflardan hem açık hem mavi
  oluyordu (düzlemesiz 37, bu başvuruyla 4 mm²).
- D: her UV adasının içinde ayrı yapılan maskeli Gauss düzleştirmesi. Başka adanın texel'i girmez. Yerel doğrusal
  kurulur: ada kenarında çekirdeğin yarısı boştur, düz ortalama farkın eğimini orada kaydırır ve basamağın bir kısmı
  kalırdı.
- İki geçiş (LEVEL_PASSES): önce bütün burunda σ = 2 mm, sonra yalnız ada kenarının 1,5 mm yakınında σ = 0,5 mm. Orta
  bantların karışması kenarın yarım milimetresinde diktir, ilk geçiş onu yakalayamaz (kanat kenarında 4 mm boyunca
  ~5 L* kalıyordu; ikinci geçişten sonra burundaki en büyük yapay basamak 2,1 L*).
- w: burunda 1, LEVEL_FEATHER_M içinde 0. Yüzün kalanındaki texel'ler değişmez.
- Burun deliği cebi (cavity > 0) ölçüye girmez: kayık izdüşüm orada deriyle deliği karıştırır.

Hata olursa çağıran çok bantlı sonucu olduğu gibi kullanır (TEXTURE_DEGRADED).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from app.pipeline.texture.hair_fill import _smoothstep, _texel_spacing
from app.pipeline.texture.projection import FLAME_HEAD_VERTEX_COUNT, FLAME_VERTEX_COUNT

if TYPE_CHECKING:
    from app.pipeline.texture.uv_raster import UVAtlas, UVRaster

log = logging.getLogger(__name__)

# Geçişler: (σ, ada kenarından erişim), metre; erişim None → adanın tamamı. İlk σ kaba tonun ölçeği: 1 mm'de ağırlıklı
# ortalamanın bulanıklığı da taşınmaya başlar, 3 mm'de kenardaki bozulmanın bir kısmı kalır (Set A, burunda 1 / 2 / 3
# mm: en büyük yapay basamak 1,6 / 2,2 / 2,5 L*; hiçbir görüntüde olmayan > 3 L* leke 15 / 13 / 13 mm²). İkinci geçişte
# σ 0,35–0,7 mm ve erişim 1–2 mm yakın sonuç verdi (en büyük basamak 1,9–2,9 L*).
LEVEL_PASSES: tuple[tuple[float, float | None], ...] = ((0.002, None), (0.0005, 0.0015))
LEVEL_FEATHER_M = 0.009  # burnun dışında düzeltme bu kadar yolda 1 → 0
LEVEL_REACH = 3.0  # Gauss çekirdeğinin yarıçapı (σ)
LEVEL_RIDGE = 0.15  # yerel doğrusal uydurmada eğimin sırtı (σ biriminde): ince adada eğim kararsız kalmasın
LEVEL_MIN_SUPPORT = 0.02  # çekirdeğin bu kadarından azı doluysa (cebin içi) düzeltme uygulanmaz
# Başvuru: fotoğrafların toplam ağırlığı bu aralıkta arttıkça video karelerinin payı 1 → 0 (Set A'da 0,005–0,15
# arasındaki eşikler dikişte aynı, tonda yakın sonuç verdi)
PHOTO_ENOUGH = (0.02, 0.1)
# Video karesinin ton çarpanı (sRGB kanalı başına medyan oran), fotoğrafların ve karenin iyi gördüğü ortak yerden
GAIN_MIN_PHOTO = 0.1  # fotoğrafların toplam ağırlığı
GAIN_MIN_VIDEO = 0.1  # karenin en iyi gördüğü yerdeki ağırlığına göre
GAIN_MIN_COLOR = 20.0  # daha koyu piksellerde oran gürültülü
GAIN_MIN_AREA_M2 = 5e-5  # ortak alan daha küçükse kare olduğu gibi kalır
GAIN_RANGE = (0.5, 2.0)


@lru_cache(maxsize=1)
def nose_vertices() -> np.ndarray:
    """FLAME burun vertex'leri (shared/flame_regions.json → nose_all)."""
    from app.config import REPO_ROOT

    regions = json.loads((REPO_ROOT / "shared" / "flame_regions.json").read_text(encoding="utf-8"))["regions"]
    idx = np.asarray(regions["nose_all"], np.int64)
    idx.setflags(write=False)
    return idx


def nose_distance(vertices: np.ndarray) -> np.ndarray:
    """(V,) burna uzaklık (m); burunda 0, göz kürelerinde sonsuz."""
    from scipy.spatial import cKDTree

    v = np.asarray(vertices, np.float64)
    dist = cKDTree(v[nose_vertices()]).query(v)[0]
    dist[FLAME_HEAD_VERTEX_COUNT:] = np.inf
    return dist


def uv_islands(faces: np.ndarray, n_vertices: int) -> np.ndarray:
    """(F,) yüzün UV adası. faces: atlas yüzleri; dikişte vertex'ler çoğaldığı için bağlı bileşen = ada."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    i = np.concatenate([faces[:, 0], faces[:, 1]])
    j = np.concatenate([faces[:, 1], faces[:, 2]])
    graph = coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(n_vertices, n_vertices))
    return connected_components(graph, directed=False)[1][faces[:, 0]]


def smooth_in_mask(values: np.ndarray, mask: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Maskeli, yerel doğrusal Gauss düzleştirme: her pikselde yalnız maskedeki komşulara a + b·dx + c·dy uydurulur
    ve a döner. values (H, W, C), mask (H, W) 0/1, sigma piksel. Döner: düzleştirilmiş değerler ve destek
    (çekirdeğin maskede kalan payı, 0–1). Maskenin kenarında doğrusal bir alan bozulmadan geçer."""
    import cv2

    radius = max(1, int(np.ceil(LEVEL_REACH * sigma)))
    u = np.arange(-radius, radius + 1, dtype=np.float32) / np.float32(sigma)
    g0 = np.exp(-0.5 * u * u)
    g0 /= g0.sum()
    g1, g2 = g0 * u, g0 * u * u

    def conv(img: np.ndarray, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
        return cv2.sepFilter2D(img, cv2.CV_32F, kx, ky, borderType=cv2.BORDER_CONSTANT)

    m = mask.astype(np.float32)
    f = values.astype(np.float32) * m[..., None]
    s, sx, sy = conv(m, g0, g0), conv(m, g1, g0), conv(m, g0, g1)
    ridge = LEVEL_RIDGE**2 * s
    sxx, syy, sxy = conv(m, g2, g0) + ridge, conv(m, g0, g2) + ridge, conv(m, g1, g1)
    # 3×3 normal denklemin ilk satırının kofaktörleri: a = (t·c0 + tx·c1 + ty·c2) / det
    c0, c1, c2 = sxx * syy - sxy * sxy, sxy * sy - sx * syy, sx * sxy - sxx * sy
    det = np.maximum(s * c0 + sx * c1 + sy * c2, 1e-12)
    # reshape: OpenCV tek kanallı görüntünün son eksenini düşürür
    t, tx, ty = (conv(f, kx, ky).reshape(f.shape) for kx, ky in ((g0, g0), (g1, g0), (g0, g1)))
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
    for i in videos:
        k = np.flatnonzero(weights[i] > 0)
        if len(k) == 0:
            continue
        w, color = weights[i][k], color_of(i, k)
        both = measured[k] & (photo_w[k] > GAIN_MIN_PHOTO) & (w > GAIN_MIN_VIDEO * w.max())
        both &= color.min(axis=1) > GAIN_MIN_COLOR
        if both.sum() >= min_texels:
            gain = np.clip(np.median(photo[k[both]] / color[both], axis=0), *GAIN_RANGE)
            color = np.minimum(color * gain.astype(np.float32), 255.0)
            log.debug("burun başvurusu: %s ton çarpanı %s", view_names[i], np.round(gain, 2).tolist())
        add(k, color, w * fade[k])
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
    for label in np.unique(island[active & measured]):
        k = np.flatnonzero(island == label)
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
            smooth, support = smooth_in_mask(diff, mask, sigma_m / texel_m)
            w = weight[k] if reach_m is None else weight[k] * (1.0 - _smoothstep(0.0, reach_m, edge_m))
            dst = active[k] & (support[r, c] > LEVEL_MIN_SUPPORT)
            out[k[dst]] += w[dst, None] * smooth[r[dst], c[dst]]
    if not np.isfinite(out[known]).all():
        raise FloatingPointError("dikiş düzlemede sonlu olmayan değer")
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def level_nose(
    vertices: np.ndarray,
    faces: np.ndarray,
    atlas: UVAtlas,
    raster: UVRaster,
    points: np.ndarray,
    blended: np.ndarray,
    covered: np.ndarray,
    cavity: np.ndarray | None,
    view_names: Sequence[str],
    weights: Sequence[np.ndarray],
    color_of: Callable[[int, np.ndarray], np.ndarray],
) -> np.ndarray:
    """bake_texture'ın tek çağrısı: burunda düzlenmiş texel rengi (M, 3). FLAME değilse blended aynen döner.

    blended, covered: çok bantlı harmanlamanın sonucu ve kapsaması; cavity: burun deliği cebi ağırlığı (M,) ya da
    None; view_names, weights: görünüm adları ve (M,) baskınlık öncesi ağırlıkları; color_of(i, texels): i. görünümün
    seçilen texel'lerdeki rengi."""
    if len(vertices) != FLAME_VERTEX_COUNT:
        return blended
    dist = nose_distance(vertices)
    # Düzeltmenin değdiği texel'ler ve onların çekirdeğine giren komşuları
    near = dist < LEVEL_FEATHER_M + LEVEL_REACH * max(sigma for sigma, _ in LEVEL_PASSES)
    sel = np.flatnonzero(near[faces].any(axis=1)[raster.tri_id])
    if len(sel) == 0:
        return blended
    vertex_weight = (1.0 - _smoothstep(0.0, LEVEL_FEATHER_M, dist)).astype(np.float32)
    tri = raster.tri_id[sel]
    weight = np.einsum("mk,mk->m", raster.bary[sel].astype(np.float32), vertex_weight[faces[tri]])
    known = covered[sel]
    measured = known if cavity is None else known & (cavity[sel] <= 0)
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
    change = np.abs(leveled - base).max(axis=1)[known & (weight > 0.5)]
    if len(change):
        log.info(
            "burunda dikiş düzleme: %d texel, renk değişimi (0–255) medyan %.1f, p99 %.1f",
            len(change),
            *np.percentile(change, [50, 99]),
        )
    out = blended.copy()
    out[sel] = leveled
    return out
