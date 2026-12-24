"""Kafa arkası, ense, tepe ve boyun: hiçbir görünümün görmediği texel'ler gerçek saç ve deri texel'lerinden.

Sahip: Eren. Faz 1.2 (docs/benzerlik_plani.md). Fotoğraflar ve video kafanın arkasını, ensenin ortasını ve
tepeyi görmez (Set A, 8 Aralık: ensenin ~%50'si, kafa arkasının ~%30'u, tepenin ~%25'i). Eskiden bu bölge saç
maskesinin medyan renginden sentetik tel deseniyle (sin/cos) ve tahmini bir ense saç çizgisiyle boyanıyordu
(blending.seed_flame_back_of_head; artık yalnız yedek yol). Şimdi:

1. Kaba renk ve saç çizgisi: FLAME baş mesh'inde harmonik (Laplace) dolgu. Görülen texel'ler köşe
   vertex'lerine toplanır; görülmeyen vertex komşularının ortalamasına eşitlenir (L x = 0). Saç rengi, deri
   rengi ve saç olasılığı ayrı alanlardır: saç çizgisi, görülen saç çizgisinin devamıdır. En yakın komşu
   kopyası her satıra sınırdaki tek texel'in rengini taşırdı (sınırdan içeri şerit); harmonik alan iki yandaki
   sınırı yumuşakça birleştirir.
2. İnce doku (saç teli, kesim izi): görülmeyen texel t, en yakın görülen texel s'nin teğet düzleminde
   aynalanır. Aynadaki noktaya yüzeyde en yakın aynı sınıftan (saç ya da deri) görülen texel u'nun
   ayrıntısı (renk − kaba renk) t'ye taşınır. Sınırda süreklidir: t → s iken u → s.
3. Sınırdan FEATHER_M içinde kaba renk, u'nunkinden harmonik alana geçer: sınırda dikiş kalmaz.

Sınıf (saç ya da deri) segmentasyonun saç maskesinden gelir; bake_texture onu görünüm ağırlığıyla texel'e
taşır. Maske yoksa tek sınıf vardır: renk yine gerçek texel'lerden gelir. Taramanın saç çizgisi biliniyorsa
(hairline) görülmeyen yerin sınıfı tahminden değil ondan gelir: tahmin çizgisi enseye 1 cm kadar iniyor, saç katmanının
kenarında kulaktan enseye V biçiminde bir ton farkı kalıyordu.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from app.pipeline.parallel import in_background, rowwise

# Kanonik FLAME çerçevesi (m). Doldurulan bölge: z < BACK_Z (kafa arkası, ense), y > TOP_Y (tepe) ya da
# y < NECK_Y (boyun). Boyunun yaka altında görülmeyen önü de aynı alanla dolar: ayrı dolgu (en yakın görülen
# boyun derisi, uzakta medyanı) boyun tabanını düz tek renge boyuyor, ense dolgusuyla ~10 L* dikiş yapıyordu.
BACK_Z = -0.025
TOP_Y = 0.080
NECK_Y = -0.060
# Kaynak texel'ler: z < SOURCE_Z, y > SOURCE_Y ya da y < NECK_Y. Yüzün önü (göz, dudak) aynaya ve kaba
# renge girmez.
SOURCE_Z = 0.025
SOURCE_Y = 0.050
HAIR_MIN = 0.5  # görülen texel'in saç oranı bundan büyükse saç sınıfı
KNOWN_MIN = 0.5  # vertex'in texel ağırlığının en az bu kadarı görülüyorsa vertex bilinir (Dirichlet koşulu)
MIN_KNOWN_VERTICES = 3  # bir sınıfın alanı için en az bilinen vertex
MIN_SOURCE_TEXELS = 200
HAIRLINE_SOFT = 0.1  # saç olasılığı 0,5 ± bu aralıkta deriden saça geçer (saç çizgisinin yumuşaklığı)
HAIRLINE_HALF_M = 0.0015  # bilinen saç çizgisinin iki yanında geçiş (hairline)
FEATHER_M = 0.006  # sınırdan bu uzaklığa kadar kaba renk aynadaki texel'inkinden harmonik alana geçer
# Aynadaki noktaya en yakın aynı sınıf texel'i en çok MIRROR_TOL_M + MIRROR_TOL_FRAC × (sınıra uzaklık) uzakta
# olmalı; değilse ayna o sınıfı görmüyordur (ör. kulak, yüz): ayrıntı aktarılmaz, kaba renk kalır.
MIRROR_TOL_M = 0.003
MIRROR_TOL_FRAC = 0.15
DETAIL_MAX = 48.0  # aktarılan ayrıntı en çok ±bu kadar (0–255): parlama ya da maske kenarı taşınmasın
# En yakın görülen texel yalnız kaynak kümesinin sınırında aranır (_boundary). Sınır: kaynak olmayan bir
# texel'e en çok BOUNDARY_TEXELS texel aralığı yakın kaynak. Adaylar önce ızgarada süzülür; hücre en az
# BOUNDARY_VOXEL_M ve BOUNDARY_VOXEL_TEXELS texel aralığı.
BOUNDARY_TEXELS = 2.0
BOUNDARY_VOXEL_M = 0.001
BOUNDARY_VOXEL_TEXELS = 4.0
BOUNDARY_MAX_CELLS = 64_000_000  # ızgara bundan büyükse hücre büyür (bellek)
GATHER_BLOCK = 1 << 16  # _gather'da bir blokta toplanan texel
SNAP_VOXEL_M = 0.002  # ayna noktası, bu ızgaradaki en yakın temsilci texel'in teğet düzlemine izdüşürülür


def back_region(points: np.ndarray) -> np.ndarray:
    """(M,) bool: kafa arkası, ense, tepe ve boyun (kanonik FLAME çerçevesi)."""
    return (points[:, 2] < BACK_Z) | (points[:, 1] > TOP_Y) | (points[:, 1] < NECK_Y)


def fill_back_of_head(
    faces: np.ndarray,
    tri_id: np.ndarray,
    bary: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    texel_color: np.ndarray,
    covered: np.ndarray,
    seen: np.ndarray,
    hair_frac: np.ndarray | None = None,
    head_vertex_count: int | None = None,
    exclude: np.ndarray | None = None,
    hairline: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Kafa arkası, ense ve tepedeki görülmeyen texel'leri doldurur → (renk, kapsama). Girdiler değişmez.

    - faces: kaynak yüzler; tri_id, bary: texel'in yüzü ve barycentric ağırlıkları (UVRaster).
    - texel_color, covered: bölge dolgusundan sonra.
    - seen: görünümlerden ağırlık alan texel'ler; yalnız bunlar kaynak olur.
    - hair_frac: görülen texel'in saç oranı (0–1); None → tek sınıf.
    - head_vertex_count: bundan küçük indeksli vertex'ler baş (FLAME'de göz küreleri dışarıda kalır).
    - exclude: kaynak olmayacak texel'ler (kulak kıvrımları).
    - hairline: (noktalar, normaller) → saç çizgisine uzaklık (metre, + deri); None → çizgi görülenden tahmin edilir."""
    from scipy.spatial import cKDTree

    faces = np.asarray(faces, np.int64)
    n_v = int(faces.max()) + 1
    head = n_v if head_vertex_count is None else min(int(head_vertex_count), n_v)

    def classes(tri: np.ndarray, p: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, ...]:
        corners = faces[tri]
        on_head = (corners < head).all(axis=1)
        region = on_head & ((p[:, 2] < SOURCE_Z) | (p[:, 1] > SOURCE_Y) | (p[:, 1] < NECK_Y))
        return corners, ~cov & on_head & back_region(p), region

    corners, target, region = rowwise(classes, tri_id, points, covered)
    source = seen & region
    if exclude is not None:
        source &= ~exclude
    if not target.any() or int(source.sum()) < MIN_SOURCE_TEXELS:
        return texel_color, covered
    is_hair = np.zeros(len(points), bool) if hair_frac is None else hair_frac >= HAIR_MIN
    tgt = np.flatnonzero(target)
    src = np.flatnonzero(source)
    # Üç iş birbirinden bağımsız: vertex alanları, saç çizgisi ve en yakın görülen texel yan yana hesaplanır.
    line = None if hairline is None else in_background(lambda: hairline(points[tgt], normals[tgt]))
    fields = in_background(
        _vertex_fields, faces, corners, bary, region, covered, seen, texel_color, hair_frac, is_hair, head
    )
    # En yakın görülen texel kaynak kümesinin sınırındadır. Bütün kaynaklarda arama 4096'lık atlasta ~150 sn.
    edge = _boundary(points, source, _texel_spacing(tri_id, points))
    dist, nearest = cKDTree(points[edge], leafsize=32).query(points[tgt], workers=-1)
    s = edge[nearest]
    known = fields.result()
    if known is None:
        return texel_color, covered
    prob, hair_col, skin_col = known

    def reflect(t: np.ndarray, s: np.ndarray) -> np.ndarray:
        """s'nin teğet düzleminde ayna: q = s − a + 2(a·n)n, a = t − s. Küre ve silindirde tam yüzey üstüne düşer."""
        a_vec = points[t].astype(np.float64) - points[s]
        n_s = normals[s].astype(np.float64)
        return points[s] - a_vec + 2.0 * np.einsum("ij,ij->i", a_vec, n_s)[:, None] * n_s

    mirror = rowwise(reflect, tgt, s)
    if line is None:
        p_t = np.clip(_at(prob, corners[tgt], bary[tgt])[:, 0], 0.0, 1.0)
        hairness = _smoothstep(0.5 - HAIRLINE_SOFT, 0.5 + HAIRLINE_SOFT, p_t)
    else:
        hairness = p_t = 1.0 - _smoothstep(-HAIRLINE_HALF_M, HAIRLINE_HALF_M, line.result())

    def coarse(t: np.ndarray, s: np.ndarray, h: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, ...]:
        """Kaba renk ve aynada aynı sınıf bulunmayan texel'in rengi: sınırdakinden kaba renge geçiş (ayrıntısız)."""
        c, w, h = corners[t], bary[t], h[:, None]
        low = h * _at(hair_col, c, w) + (1.0 - h) * _at(skin_col, c, w)
        blend = np.clip(d / FEATHER_M, 0.0, 1.0)[:, None]
        return low, blend, texel_color[s] + blend * (low - texel_color[s])

    low_t, blend, out = rowwise(coarse, tgt, s, hairness, dist)
    t_hair = p_t >= 0.5

    def add_detail(cls: bool, field: np.ndarray) -> None:
        """Sınıfın texel'lerine aynadaki ayrıntı; yalnız kendi satırlarını yazar."""
        sel = np.flatnonzero(t_hair == cls)
        cls_src = src[is_hair[src] == cls]
        if len(sel) == 0 or len(cls_src) < MIN_SOURCE_TEXELS:
            return
        hit, u = _mirror_texels(
            points, normals, cls_src, mirror[sel], MIRROR_TOL_M + MIRROR_TOL_FRAC * dist[sel]
        )

        def detailed(row: np.ndarray, u: np.ndarray) -> np.ndarray:
            low_u = _at(field, corners[u], bary[u])
            detail = np.clip(texel_color[u] - low_u, -DETAIL_MAX, DETAIL_MAX)
            return low_u + detail + blend[row] * (low_t[row] - low_u)

        out[sel[hit]] = rowwise(detailed, sel[hit], u)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(add_detail, (True, False), (hair_col, skin_col)))

    color = texel_color.copy()
    color[tgt] = np.clip(out, 0.0, 255.0)
    cov = covered.copy()
    cov[tgt] = True
    return color, cov


def _texel_spacing(tri_id: np.ndarray, points: np.ndarray) -> float:
    """Texel aralığı (m): aynı üçgende art arda gelen texel'lerin uzaklığının medyanı.

    Raster texel'leri satır sırasındadır (uv_raster): aynı üçgende art arda iki texel aynı satırda komşudur.
    Sıra başkaysa aralık büyük çıkar; o zaman sınır araması yalnız yavaşlar, sonuç değişmez."""
    i = np.arange(0, len(tri_id) - 1, max(1, len(tri_id) // 200_000))
    i = i[tri_id[i] == tri_id[i + 1]]
    if len(i) == 0:
        return BOUNDARY_VOXEL_M
    return float(np.median(np.linalg.norm(points[i + 1] - points[i], axis=1)))


def _boundary(points: np.ndarray, source: np.ndarray, spacing: float) -> np.ndarray:
    """Kaynak kümesinin sınırındaki texel'lerin indeksleri: kaynak olmayan bir texel'e 3B'de en çok
    BOUNDARY_TEXELS × spacing yakın kaynaklar. Sınır yoksa bütün kaynaklar.

    Görülmeyen bir noktaya en yakın görülen texel sınırdadır. Kafa gibi bir yüzeyde kaynak kümesinin içindeki
    bir texel uzaklığın yerel en küçüğü olmaz. Set A'da (9 Aralık) 3 milyon hedefin hepsinde tam aramayla aynı
    texel'i buldu; sınır kaynakların %0,65'i. Adaylar önce kaba ızgarada süzülür: kendi hücresinde ya da komşu
    hücrede öteki türden texel olanlar. Hücre birkaç texel aralığıdır: sınır texel'i adaylardan kaçmaz."""
    from scipy.spatial import cKDTree

    src = np.flatnonzero(source)
    spacing = max(float(spacing), 1e-6)
    low, high = _bounds(points)
    span = high.astype(np.float64) - low + 1e-9
    voxel = max(
        BOUNDARY_VOXEL_M,
        BOUNDARY_VOXEL_TEXELS * spacing,
        float(np.prod(span) / BOUNDARY_MAX_CELLS) ** (1.0 / 3.0),
    )
    flat, shape = _voxel_keys(points, voxel)
    near = []
    for kind in (~source, source):
        occ = np.zeros(int(np.prod(shape)), bool)
        occ[flat[kind]] = True
        near.append(_dilate_box3(occ.reshape(shape)).ravel()[flat])
    cand = np.flatnonzero(source & near[0])
    other = np.flatnonzero(~source & near[1])
    if len(cand) == 0 or len(other) == 0:
        return src
    d_other, _ = cKDTree(points[other]).query(
        points[cand], workers=-1, distance_upper_bound=BOUNDARY_TEXELS * spacing
    )
    edge = cand[np.isfinite(d_other)]
    return edge if len(edge) else src


def _dilate_box3(occ: np.ndarray) -> np.ndarray:
    """3B ikili genişletme, 3×3×3 kutu (scipy binary_dilation(occ, ones((3, 3, 3))) ile aynı; dışı boş sayılır).

    Kutu ayrılabilir: eksen başına bir komşu genişletmesi. 64 milyon hücrede ~4 kat hızlı."""
    out = occ.copy()
    for axis in range(occ.ndim):
        prev = out.copy()
        lo = [slice(None)] * occ.ndim
        hi = [slice(None)] * occ.ndim
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        out[tuple(lo)] |= prev[tuple(hi)]
        out[tuple(hi)] |= prev[tuple(lo)]
    return out


def _mirror_texels(
    points: np.ndarray, normals: np.ndarray, cand: np.ndarray, query: np.ndarray, tol: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Ayna noktalarına yüzeyde en yakın aday texel'ler → (sorgu satırları, texel indeksleri).

    Yalnız `tol` içinde texel bulunan satırlar döner. Teğet düzlem aynası yüzeyin içine ya da dışına
    düşebilir (kafa küre değil); KD ağacı boş uzaydaki sorguda yavaştır (Set A'da deri sınıfı 23 sn). Önce
    SNAP_VOXEL_M ızgarasında birer temsilciden oluşan kaba ağaçta en yakın temsilci bulunur. Nokta onun teğet
    düzlemine izdüşürülür ve ince ağaç bu noktada sorgulanır (~2 sn). Texel, boş uzaydaki tam en yakından
    medyan ~0,1 mm uzakta; kabul kararı Set A'da %99,97 aynı."""
    from scipy.spatial import cKDTree

    flat, _ = _voxel_keys(points[cand], SNAP_VOXEL_M)
    rep = cand[np.unique(flat, return_index=True)[1]]
    reach = SNAP_VOXEL_M * float(np.sqrt(3.0))  # bir texel'in temsilcisine en büyük uzaklığı
    d_rep, i_rep = cKDTree(points[rep]).query(
        query, workers=-1, distance_upper_bound=float(tol.max()) + reach
    )
    rows = np.flatnonzero(d_rep - reach <= tol)  # tol içinde texel olabilecek satırlar (inf düşer)
    if len(rows) == 0:
        return rows, rows

    def onto_plane(row: np.ndarray, f: np.ndarray) -> np.ndarray:
        n_f = normals[f].astype(np.float64)
        off = query[row] - points[f]
        return query[row] - np.einsum("ij,ij->i", off, n_f)[:, None] * n_f

    on_plane = rowwise(onto_plane, rows, rep[i_rep[rows]])
    u = cand[cKDTree(points[cand]).query(on_plane, workers=-1)[1]]
    ok = rowwise(lambda row, u: np.linalg.norm(query[row] - points[u], axis=1) <= tol[row], rows, u)
    return rows[ok], u[ok]


def _bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """points.min(axis=0) ve points.max(axis=0). Sütun sütun: üç uzunluklu satırlarda numpy'nin axis=0'ı ~18 kat
    yavaştır (10 milyon texel'de 0,37 sn)."""
    columns = [points[:, k] for k in range(points.shape[1])]
    return np.array([c.min() for c in columns]), np.array([c.max() for c in columns])


def _voxel_keys(points: np.ndarray, voxel: float) -> tuple[np.ndarray, tuple[int, ...]]:
    """Noktaların ızgara hücresi (düz indeks) ve ızgara boyutu; her yanda bir boş hücre payı vardır."""
    low, high = _bounds(points)

    def cells(p: np.ndarray) -> np.ndarray:
        return np.floor((p - low) / voxel).astype(np.int64) + 1

    shape = tuple(int(n) + 2 for n in cells(high[None])[0])  # en büyük hücre en büyük koordinatındır
    return rowwise(lambda p: np.ravel_multi_index(tuple(cells(p).T), shape), points), shape


def _vertex_fields(
    faces: np.ndarray,
    corners: np.ndarray,
    bary: np.ndarray,
    region: np.ndarray,
    covered: np.ndarray,
    seen: np.ndarray,
    texel_color: np.ndarray,
    hair_frac: np.ndarray | None,
    is_hair: np.ndarray,
    head: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Baş vertex'lerinde harmonik alanlar: (saç olasılığı (V, 1), saç rengi (V, 3), deri rengi (V, 3)).

    Vertex'ler yalnız `region` içindeki texel'lerden beslenir. Yüzün önü veri olarak girmez; oradaki
    vertex'ler serbest kalır ve kafa arkasının çözümünü etkilemez. Bir sınıfın bilinen vertex'i yoksa
    (ör. saçsız kişi) o sınıfın alanı ötekine eşitlenir, olasılık 0 ya da 1 olur. İki sınıf da yoksa None."""
    n_v = int(faces.max()) + 1
    adj = _adjacency(faces, head)
    if hair_frac is None:
        total, _ = _gather(corners, bary, region, n_v)
        enough = total > 0
        cw, csum = _gather(corners, bary, covered & region, n_v, texel_color)
        known = enough & (cw >= KNOWN_MIN * total)
        if int(known[:head].sum()) < MIN_KNOWN_VERTICES:
            return None
        skin = _harmonic(adj, csum[:head] / np.maximum(cw[:head], 1e-12)[:, None], known[:head])
        return np.zeros((head, 1)), skin, skin
    seen_head = seen & region
    jobs = (
        (region, None),
        (seen_head, hair_frac[:, None]),
        (seen_head & is_hair, texel_color),
        (seen_head & ~is_hair, texel_color),
    )
    with ThreadPoolExecutor(len(jobs)) as pool:
        sums = list(pool.map(lambda job: _gather(corners, bary, job[0], n_v, job[1]), jobs))
    (total, _), (sw, psum), (hw, hsum), (kw, ksum) = sums
    known = (total > 0) & (sw >= KNOWN_MIN * total)
    p_v = psum[:, 0] / np.maximum(sw, 1e-12)
    known_h = (known & (p_v >= 0.5) & (hw > 0))[:head]
    known_s = (known & (p_v < 0.5) & (kw > 0))[:head]
    has_h, has_s = int(known_h.sum()) >= MIN_KNOWN_VERTICES, int(known_s.sum()) >= MIN_KNOWN_VERTICES
    if not (has_h or has_s):
        return None
    hair = _harmonic(adj, hsum[:head] / np.maximum(hw[:head], 1e-12)[:, None], known_h) if has_h else None
    skin = _harmonic(adj, ksum[:head] / np.maximum(kw[:head], 1e-12)[:, None], known_s) if has_s else None
    if hair is None or skin is None:
        only = hair if hair is not None else skin
        return np.full((head, 1), 1.0 if hair is not None else 0.0), only, only
    prob = _harmonic(adj, p_v[:head, None], known[:head])
    return prob, hair, skin


def _gather(
    corners: np.ndarray, bary: np.ndarray, mask: np.ndarray, n_v: int, values: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Seçili texel'lerin barycentric ağırlıklarını (ve ağırlıklı değerlerini) köşe vertex'lerinde toplar.

    Bloklar sırayla işlenir ve her blok, önceki toplamın üstüne eklenir: sonuç tek parça toplamla bit bit aynıdır,
    milyonlarca satırlık ara diziler kurulmaz."""
    sel = np.flatnonzero(mask)
    sums = np.zeros((1 if values is None else 1 + values.shape[1], n_v))
    for start in range(0, len(sel), GATHER_BLOCK):
        at = sel[start : start + GATHER_BLOCK]
        w = bary[at].astype(np.float64)
        weights = [w] if values is None else [w, *(w * v[:, None] for v in values[at].astype(np.float64).T)]
        idx = np.concatenate([np.arange(n_v), corners[at].ravel()])
        for total, part in zip(sums, weights, strict=True):
            total[:] = np.bincount(idx, weights=np.concatenate([total, part.ravel()]), minlength=n_v)
    return sums[0], None if values is None else sums[1:].T


def _adjacency(faces: np.ndarray, head: int) -> Any:
    """Baş vertex'lerinin kenar komşuluğu (ikili, simetrik; scipy.sparse.csr_matrix)."""
    from scipy.sparse import coo_matrix

    f = faces[(faces < head).all(axis=1)]
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    adj = coo_matrix((np.ones(len(i)), (i, j)), shape=(head, head)).tocsr()
    adj = (adj + adj.T).tocsr()
    adj.data[:] = 1.0
    return adj


def _harmonic(adj: Any, values: np.ndarray, known: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Bilinen vertex'ler sabit, ötekiler komşularının ortalaması (çizge Laplace'ı, L x = 0). Bilinen vertex'e
    bağlı olmayan bileşenler eps ile bilinenlerin ortalamasına gider (tekil sistem olmasın)."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu

    out = np.asarray(values, np.float64).copy()
    free, fixed = np.flatnonzero(~known), np.flatnonzero(known)
    if len(free) == 0 or len(fixed) == 0:
        return out
    mean = out[fixed].mean(axis=0)
    a_free = adj[free]
    lap = (diags(np.asarray(a_free.sum(axis=1)).ravel() + eps) - a_free[:, free]).tocsc()
    rhs = a_free[:, fixed] @ out[fixed] + eps * mean
    out[free] = splu(lap).solve(np.asarray(rhs, np.float64))
    return out


def _at(field: np.ndarray, corners: np.ndarray, bary: np.ndarray) -> np.ndarray:
    """Vertex alanını texel'lere barycentric ağırlıkla taşır: (K, C)."""
    return np.einsum("kj,kjc->kc", bary.astype(np.float64), field[corners])


def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)
