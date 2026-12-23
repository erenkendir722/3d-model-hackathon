"""Saç katmanı (Faz 2.8). Sahip: Eren.

Taramanın gördüğü saç, oturtmanın (Yol 1) kafa derisinin üstünde düzgün bir kalınlık katmanı olur (GLB'nin `hair`
düğümü, export.py). Yüz, burun, kameralar ve doku Yol 1'deki gibi kalır; kafanın yalnız saçın altındaki arkası içeri
alınır, kulaklar taramadaki yerlerine kayar (3. adım). Ölçüm ve düzenleme yalnız `head` düğümünü okur. Giriş noktası
scan_hair:

1. Hiza: tarama, yüz noktalarıyla kafanın kanonik çerçevesine taşınır (align.py). Artık büyükse tarama bu kafaya ait
   sayılmaz, saç çıkarılmaz.
2. Gözlenen saç (observed_hair): taramanın Poisson yüzeyinden (dense/head_poisson.ply; COLMAP budadığı için yalnız
   gözlenen yer) saç bölgesi kesilir. Poisson vertex'ine çevresindeki tarama noktalarının saç oyu taşınır (points.py);
   üç köşesi de saç olan üçgenler alınır, kaş bölgesi ve küçük parçalar atılır, mesh sadeleştirilir. Vertex başına:
     - güven: en dik bakış açısı, yerel nokta gürültüsü ve yüzeyin sınırına uzaklık (surface_confidence). Video göz
       hizasında, ön yayda çekilir: tepe yalnız yandan sıyırarak, kafa arkası hiç görülmez. Set A'da (12 Aralık)
       tepenin orta çizgisinde Poisson iki yarıyı birleştirirken sırt bırakıyordu, tepe yüzeyi buruşuktu, sınırları
       sarkıktı,
     - renk: saç noktalarının ortalaması. Saçın L* dağılımından çok açık noktalar atılır: silüet kenarında arka plan
       ya da ışık yansıması (Set A'da tepedeki saç noktalarının %12'si renksiz beyazdı, modelde deri gibi
       görünüyordu).
   Deri kanıtı: saçsız ve rengi (a*, b*) deriye yakın tarama noktaları. Silüet kenarının renksiz açık noktaları deri
   sayılmaz.
3. Başın arkası (tuck_scalp; Eren, 22 Aralık): Yol 1'in kafası arkada gerçek saçtan büyük (fotoğraflar kafanın
   derinliğini görmüyor). Set A: gözlenen saçın %27'si kafa derisinin içindeydi (p5 −10,9 mm); fotoğraf silüetlerinde
   köşeler saçsızken ~6 mm, orta 11–15 mm dışarıdaydı. Kafa derisi orada gözlenen saçın altına iner. Saçı inceltmek
   yetmez: orada saç zaten en ince hâlindeydi. Kulaklar taramadaki yerlerine gider (ear_shift).
4. Katman (build_hair):
     - FLAME'in kafa derisi bölgesi Loop ile inceltilir. Normali gözlenen saça çarpan vertex'te kalınlık verisi, normal
       çevresindeki saç noktalarının yüksekliğidir (COLUMN_PERCENTILE; Poisson'un buruşuk yerinde ilk çarpma iç
       kıvrımda kalıyordu); ağırlığı çarpma noktasındaki güvendir,
     - katman: gözlenen saçın altı ve deri kanıtı olmayan görülmeyen kafa derisi (ense çizgisinin üstü; kulakların
       gerisi ya da kaş hizasının üstü). Yüz, göz ve kulak bölgesi dışarıda,
     - kalınlık zarı: veri (güvenle) + komşu farkı (SMOOTHING) + sınırda hedef (saç çizgisinde SCALP_MARGIN_M, ensede
       SHELL_NAPE_THICKNESS_M). İyi görülen yanlarda taramanın şekli kalır, tepe ve arka düzleşir, görülmeyen yer
       kenardan dolar. Saç kafadan ayrılıp sarkamaz (Set A'da gerek yok: en kalın yer 15 mm),
     - kafa derisinin yine de içinde kalan saç: katman orada en ince hâlinde (SCALP_MARGIN_M) kafa derisini izler,
     - renk: aynı noktalardan, o yüksekliğe yakın olanların ortalaması; olmayan yer harmonik dolar,
     - son denetim: saç vertex'lerinin kafa derisine işaretli uzaklığı (rapor: içeride kalan pay, en yakın).
Renk taramanın nokta renkleridir (video tonu); doku aşaması dokunun video ton eğrisiyle fotoğraf tonuna getirir
(tone_colors).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.pipeline.scan.points import HAIR_VOTE_MIN

log = logging.getLogger(__name__)

POISSON_FILE = "head_poisson.ply"  # iş klasöründe dense/ altında (dense.dense_surface)
# Yüz noktası hizasının artığı (medyan) bundan büyükse tarama bu kafaya ait sayılmaz (başka kişi ya da bozuk
# tarama). Set A'nın taramasına kendi kafası 2,09 mm (MediaPipe'ın üçgenlenmiş noktaları yüzeyden ~2 mm sapıyor),
# FLAME'in ortalama yüzü 3,33 mm; 200 rastgele FLAME yüzü medyan 4,05 mm, yalnız %2'si 3 mm'nin altında. Kesin bir
# kimlik denetimi değil: birbirine benzeyen iki yüz geçebilir (sentetik kişi çiftlerinin %26'sı).
SCAN_ALIGN_MAX_RESIDUAL_MM = 3.0
# Poisson vertex'inin saç oyu: VOTE_RADIUS_M içindeki en yakın VOTE_KNN oylu tarama noktasının ortalaması. Üçgen, üç
# köşesi de saç (≥ points.HAIR_VOTE_MIN) ise saçtır. Vertex rengi de aynı komşuluktan.
VOTE_KNN = 8
VOTE_RADIUS_M = 0.003
MIN_PIECE_SHARE = 0.02  # toplam saç alanının bu payından küçük parçalar atılır (kaş, bölütleme kaçağı)
# Kaş bölgesi: FLAME göz merkezine göre kapak maskesinin elipsi (eyelids.MASK_SEMI_AXES_M). Kaş oran ~1,1–1,3'te; saç
# çizgisi Set A'da göz hizasının 30–45 mm üstünde (oran > 2). Saç maskesi kaşı da kapsar (masks.frame_masks); kaş
# saç katmanına girmez.
BROW_ZONE_RATIO = 1.6
BROW_ZONE_BACK_M = -0.010  # göz merkezinin bu kadar gerisi (şakak) kaş bölgesi değil
TARGET_FACES = 20000  # sadeleştirme: Set A'da 10,5 bin vertex, Poisson yüzeyinden sapma p99 0,14 mm
SCALP_MARGIN_M = 0.001  # katman kafa derisinin en az bu kadar dışında
# Göz bölgesi (şablonda): göz merkezine göre kapak maskesinin elipsinde (eyelids.MASK_SEMI_AXES_M) bu orana kadar ve
# göz merkezinin en çok bu kadar gerisinde. Katman oraya girmez, kaş hizası da onun üst sınırıdır.
EYE_REGION_RATIO = 1.1
EYE_REGION_BACK_M = -0.012
# Güven (gözlenen saç vertex'i): cos²(en dik bakış) · σ0² / (σ0² + σ²) · smoothstep(sınıra uzaklık / CONF_EDGE_M).
# σ: CONF_RADIUS_M içindeki saç noktalarının normal boyunca artığının sağlam yayılımı. Set A (12 Aralık, medyan):
# yanlarda bakış 29°, σ 0,27 mm; tepede 46°, 0,83 mm; sırtta 48°, 1,25 mm; tepede sınıra uzaklık 3,7 mm (delikli).
CONF_NOISE_M = 0.0005
CONF_RADIUS_M = 0.004
CONF_KNN = 64
CONF_EDGE_M = 0.008  # Poisson'un budanmış kenarı (tarama bitiyor) sarkar: orada güven 0, bu uzaklıkta tam
# Renk: saç noktasının L*'ı saç medyanını max(LIGHT_MIN_DELTA_L, LIGHT_MAD_K · MAD)'den fazla aşarsa atılır. Set A:
# eşik L* 65,8; tepedeki saç noktalarının %14,6'sı, yanların %0,2'si.
LIGHT_MIN_DELTA_L = 20.0
LIGHT_MAD_K = 2.5
# Deri kanıtı: saçsız noktanın (a*, b*)'si saçsız noktaların medyanına max(SKIN_AB_FLOOR, SKIN_AB_RATIO · kroma)'dan
# yakın (L* gölgeyle oynar, bakılmaz). Set A: yüz ve yandaki saçsız noktaların %95–96'sı deri; arka ve tepedeki
# renksiz açık noktaların (kroma ~3) hiçbiri.
SKIN_AB_RATIO = 0.6
SKIN_AB_FLOOR = 8.0
SKIN_VOXEL_M = 0.001  # deri kanıtı ve saç noktaları bu voksellerde tutulur
# Saç altı arama: katman vertex'inin normali boyunca dışa REACH_OUT_M (saç kalınlığı), içe REACH_IN_M (giriş).
# Çarpılan saç üçgeninin normali katman normaline en az HIT_MIN_COS (eğik çarpma: saçın kıvrıldığı kenar, kulak üstü).
REACH_OUT_M = 0.04
REACH_IN_M = 0.02
HIT_MIN_COS = 0.3
SKIN_SUPPORT_M = 0.004  # en yakın deri kanıtı bundan yakınsa vertex deridir: görülmeyen dolgu almaz
# Kalınlık ve renk verisi: katman vertex'inin normali çevresinde COLUMN_RADIUS_M silindirdeki saç noktaları (normal
# boyunca −REACH_IN_M … REACH_OUT_M), en az COLUMN_MIN_POINTS. Renk o yüksekliğin COLUMN_COLOR_BAND_M içindekilerden.
# Set A: tepede ilk çarpma medyandan p90 2,5 mm, yanlarda 8,9 mm alçak (iç kıvrım, sarkan saçın altı).
# Yükseklik: pürüzlü saçın dış hattını tümseklerin ucu çizer; medyanla düzgün katman onun altında kalıyordu. Eren'in iki
# çekiminde katmanın foto silüetine ortalama uzaklığı (13 yön, gerçek kameralar) 3,0 → 2,3 mm ve 2,7 → 2,5 mm.
COLUMN_RADIUS_M = 0.003
COLUMN_QUERY_M = 0.015  # aday noktalar: çarpma noktası çevresinde bu yarıçapta
COLUMN_MIN_POINTS = 3
COLUMN_PERCENTILE = 75.0
COLUMN_COLOR_BAND_M = 0.002
SHELL_NAPE_THICKNESS_M = 0.0015  # katmanın ense çizgisindeki kalınlığı (saç orada incelir)
# Ense çizgisi: kulak arkasında (baş merkezinden yön; 0 ön, ±180 arka) gözlenen saçın en altı. Yeterli saç yoksa
# kulak bölgesinin alt sınırı.
NAPE_SECTOR_DEG = (100.0, 170.0)
NAPE_PERCENTILE = 2.0
NAPE_MIN_VERTICES = 50
# Görülmeyen dolgu yalnız kulakların gerisinde (koronal düzlem + pay) ya da kaş hizasının üstünde: çene altı ve boyun
# önü görülmese de saç değildir.
SHELL_FRONT_MARGIN_M = 0.01
CAP_SUBDIVISIONS = 2  # Loop: FLAME'in kafa derisi üçgeni (kenar 5–10 mm) → 1,5–2,5 mm
# Kulak kepçesi (şablonda): kulak kutusunda (texture.projection.flame_ear_region > 0,5) ve en uzun kenarı bundan kısa
# vertex'ler (830). Kutunun geri kalanı kulağın arkası ve üstündeki kafa yanıdır (seyrek örgü): orada saç olabilir.
PINNA_MAX_EDGE_M = 0.006
# Kalınlık zarı: kenar başına (t_i − t_j)² ağırlığı. Güveni w olan veri ~h·√(1,5·SMOOTHING / w) ölçeğinde düzleşir
# (h kenar uzunluğu): Set A'da yanlarda ~6 mm, tepe ve sırtta ~25 mm.
SMOOTHING = 3.75
EDGE_WEIGHT = 1.0  # verisiz sınır vertex'inde (ense, dolgunun ucu) hedef kalınlığın ağırlığı (veri en çok 1)
# Kenar: katman sınırından bu uzaklıkta kafa derisine iner (smoothstep). Set A'da sınırda kalınlık önde p50 3 mm, yanda
# 4 mm (p90 8 mm): gözlenen saç orada kesik bitiyor; inmeden kask kenarı gibi basamak kalıyordu.
EDGE_TAPER_M = 0.005
# Başın arkasını içeri alma (tuck_scalp). Yön baş merkezinden: 0 ön, 180 arka. Veri TUCK_DATA_AZ_DEG'in gerisinden gelir;
# TUCK_FREE_AZ_DEG'den öndeki her şey ve TUCK_FREE_MIN_EL_DEG'in altındaki boyun sabittir. Kulak kepçesi 112–130°'de.
TUCK_CLEARANCE_M = 0.0015  # kafa derisi gözlenen saçın en az bu kadar altına iner
TUCK_DATA_AZ_DEG = 95.0
TUCK_FREE_AZ_DEG = 80.0
TUCK_FREE_MIN_EL_DEG = -40.0
# Taranmamış yer yerinde tutulmaz, komşusunun kaymasını yumuşakça sürdürür. Set A'da arkanın ortası taranmamıştı ve
# "profilde silüete uyuyor" diye tutuluyordu; o ölçüde ±90° kameralar ~12° yanlıştı. Gerçek kameralarla (fotoğraflar
# taramanın içine yerleştirildi) orta, fotoğraf silüetinin 11–15 mm dışında; bırakılınca ~6 mm, başın arkası da
# taranınca (ikinci çekim) ~1 mm içinde.
# Bükülme ağırlığı. Set A: 5'te kusur sayacı 2 sivri buluyor ve sağ köşe fotoğraf silüetinin ~3 mm içine giriyor;
# 40'ta 0 sivri. Kaymanın yerel pürüzü (Laplace) TUCK_MAX_ROUGH_M'yi aşarsa ağırlık ikiye katlanıp yeniden çözülür:
# ikinci çekimde 40'ta pürüz 0,74 mm ve kulak kenarında 1 sivri, 80'de 0,66 mm ve sivri yok.
TUCK_SMOOTHING = 40.0
TUCK_SMOOTHING_ROUNDS = 4
TUCK_MAX_ROUGH_M = 0.0007
# Bundan büyük kayma akla yatkın değil: saç kullanılmaz. FLAME nüfusunda kafa boyunun (glabella–arka) std'si 7,5 mm.
TUCK_MAX_M = 0.025
# Kulağın yeri (ear_shift): kepçenin dışa bakan vertex'leri taramanın deri noktalarına yalnız ötelemeyle oturtulur.
# FLAME kulağı gerçek kulağa benzemediği için en uzaktaki vertex'ler (1 − EAR_KEEP) sayılmaz. Eren'in iki taramasında
# dört kulağın üçü 0,8–0,9 mm artıkla oturdu (kepçenin %87–90'ı 3 mm içinde), hedefler 3,7–7,1 mm; ilk taramanın az
# görülen sol kulağı 1,24 mm ve %74: ona uyulmaz. Taramadan yer alınmayınca kulak komşu derinin kaymasına uyuyordu ve
# ikinci taramada sağ kulak gerçek yerinden uzaklaşıyordu (6,5 → 14 mm).
EAR_KEEP = 0.7
EAR_REACH_M = 0.012
EAR_NEAR_M = 0.003
EAR_MAX_RESIDUAL_M = 0.001
EAR_MIN_SHARE = 0.8
# Kulağın EAR_AROUND_M çevresinde bundan az deri noktası varsa kulak görünmüyordur (saç örtüyor); bulunan yer bundan
# uzaksa eşleme yanlıştır (nüfusta kulağın yeri birkaç mm oynar). İkisinde de kulak komşu deriye uyar.
EAR_AROUND_M = 0.055
EAR_MIN_POINTS = 500
EAR_MAX_SHIFT_M = 0.015
EAR_WEIGHT = 1.0e4  # kulağın bilinen yeri, çevresindeki deriden çok daha güvenilir: tam tutulur
PUSH_ROUNDS = 4  # son denetimde itme: tur başına en yakın üçgen yeniden bulunur
PUSH_TOLERANCE = 1e-5  # bundan az eksik pay itilmez, bundan sığ nokta içeride sayılmaz (sayısal gürültü)


@dataclass
class HairSurface:
    """Gözlenen saç yüzeyi, kanonik çerçeve (metre); üçgenler dışa bakar."""

    vertices: np.ndarray  # (N, 3) float64
    faces: np.ndarray  # (F, 3) int64
    colors: np.ndarray  # (N, 3) uint8 sRGB (video tonu), açık aykırılar hariç saç noktalarından
    info: dict[str, Any] = field(default_factory=dict)
    confidence: np.ndarray | None = None  # (N,) [0, 1] (surface_confidence); None: hepsi 1
    points: np.ndarray | None = (
        None  # (M, 3) saç noktaları (açık aykırılar hariç, voksel ortalaması); None: yok
    )
    point_colors: np.ndarray | None = None  # (M, 3) uint8 sRGB (video tonu)
    skin_points: np.ndarray | None = None  # (M, 3) deri kanıtı (skin_evidence); None: yok


@dataclass
class HairMesh:
    """GLB'nin `hair` düğümü: FLAME kafa derisinin üstünde saç katmanı, kanonik çerçeve (metre)."""

    vertices: np.ndarray  # (N, 3) float32
    faces: np.ndarray  # (F, 3) int64, dışa bakan
    colors: np.ndarray  # (N, 3) uint8 sRGB
    info: dict[str, Any] = field(default_factory=dict)
    # (V, 3) metre: kafanın vertex'lerine eklenecek kayma (tuck_scalp). Katman bu kafanın üstüne kuruludur; ikisi birlikte
    # kullanılır. None: kafa aynen
    head_offset: np.ndarray | None = None


@dataclass
class RayHits:
    """hair_under sonucu, ışın başına."""

    has: np.ndarray  # (N,) bool
    s: np.ndarray  # (N,) n_h · (o − q): + = başlangıç saç yüzeyinin dışında (giriş), − = altında
    q: np.ndarray  # (N, 3) çarpma noktası
    n_h: np.ndarray  # (N, 3) çarpılan üçgenin normali
    tri: np.ndarray  # (N,) int64 çarpılan üçgen; çarpmayanda 0
    bary: np.ndarray  # (N, 3) çarpma noktasının üçgendeki barisentrik koordinatı


# ---------------------------------------------------------------- geometri yardımcıları


def face_areas(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)


def face_components(faces: np.ndarray, n_verts: int) -> np.ndarray:
    """(F,) üçgenin bağlı parça etiketi (ortak vertex üzerinden)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    adj = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_verts, n_verts))
    _, label = connected_components(adj, directed=False)
    return label[faces[:, 0]]


def _keep_large_pieces(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Toplam alanın MIN_PIECE_SHARE'inden küçük parçaları atılmış üçgenler."""
    if not len(f):
        return f
    _, inv = np.unique(face_components(f, len(v)), return_inverse=True)
    piece_area = np.bincount(inv, face_areas(v, f))
    return f[piece_area[inv] >= MIN_PIECE_SHARE * piece_area.sum()]


def _compact(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kullanılan vertex'ler, yeniden numaralanmış üçgenler ve eski indeksler."""
    used = np.unique(f)
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    return v[used], remap[f], used


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # alan ağırlıklı
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)


def _edges(f: np.ndarray) -> np.ndarray:
    """(E, 2) tekil kenarlar, küçük indeks önde."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0)


def _boundary_vertices(f: np.ndarray) -> np.ndarray:
    """Tek üçgene ait kenarların vertex'leri."""
    f = np.asarray(f, np.int64)
    if not len(f):
        return np.zeros(0, np.int64)
    n = int(f.max()) + 1
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    key, cnt = np.unique(e[:, 0] * n + e[:, 1], return_counts=True)
    once = key[cnt == 1]
    return np.unique(np.concatenate([once // n, once % n]))


def _adjacency(f: np.ndarray, n_verts: int) -> Any:
    import scipy.sparse as sp

    e = _edges(f)
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_verts, n_verts)).tocsr()
    return a + a.T


def _pinna(template: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(V,) bool şablonda kulak kepçesi: kulak kutusunda ve en uzun kenarı PINNA_MAX_EDGE_M'den kısa."""
    from app.pipeline.texture.projection import flame_ear_region

    e = _edges(np.asarray(faces, np.int64))
    length = np.linalg.norm(template[e[:, 0]] - template[e[:, 1]], axis=1)
    longest = np.zeros(len(template))
    np.maximum.at(longest, e[:, 0], length)
    np.maximum.at(longest, e[:, 1], length)
    box = np.asarray(flame_ear_region(template), np.float64) > 0.5
    return box & (longest > 0.0) & (longest < PINNA_MAX_EDGE_M)


def _distance_to_boundary(v: np.ndarray, f: np.ndarray, limit: float) -> np.ndarray:
    """(N,) yüzey üzerinden (kenar uzunluklarıyla) en yakın sınır vertex'ine uzaklık, en çok limit."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    b = _boundary_vertices(f)
    if not len(b):
        return np.full(len(v), limit)
    e = _edges(f)
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    g = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr()
    d = dijkstra(g, directed=False, indices=b, min_only=True, limit=limit)
    return np.minimum(np.asarray(d, np.float64).reshape(-1), limit)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _scene(v: np.ndarray, f: np.ndarray) -> Any:
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(v, np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(f, np.uint32)),
    )
    return scene


def signed_distance(points: np.ndarray, v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """(N,) noktanın mesh'e işaretli uzaklığı (+ = dışarıda: en yakın üçgenin normali yönünde), mesh birimiyle."""
    import open3d as o3d

    ans = _scene(v, f).compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(points, np.float32)))
    q = ans["points"].numpy().astype(np.float64)
    n = ans["primitive_normals"].numpy().astype(np.float64)
    d = np.asarray(points, np.float64) - q
    return np.sign(np.einsum("ij,ij->i", d, n)) * np.linalg.norm(d, axis=1)


def push_out(
    points: np.ndarray, v: np.ndarray, f: np.ndarray, margin: float
) -> tuple[np.ndarray, np.ndarray]:
    """Mesh'in margin'den yakınındaki ya da içindeki noktaları en yakın üçgenin normali boyunca margin'e iter. Tur
    başına yeniden ölçülür (içbükey yerde en yakın üçgen değişir). Dönen: itilmiş noktalar ve nokta başına toplam
    itme (birim mesh'in)."""
    import open3d as o3d

    out = np.array(points, np.float64, copy=True)
    total = np.zeros(len(out))
    scene = _scene(v, f)
    for _ in range(PUSH_ROUNDS):
        ans = scene.compute_closest_points(o3d.core.Tensor(out.astype(np.float32)))
        q = ans["points"].numpy().astype(np.float64)
        n = ans["primitive_normals"].numpy().astype(np.float64)
        d = out - q
        sd = np.sign(np.einsum("ij,ij->i", d, n)) * np.linalg.norm(d, axis=1)
        need = sd < margin - PUSH_TOLERANCE
        if not need.any():
            break
        step = margin - sd[need]
        out[need] += step[:, None] * n[need]
        total[need] += step
    return out, total


def _drop_inside(
    v: np.ndarray, f: np.ndarray, flame_v: np.ndarray, flame_f: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """İtmeden sonra hâlâ FLAME'in içinde kalan vertex'e değen üçgenler atılır: içbükey kıvrımda (kulak arkası) en
    yakın üçgen tur başına değişip itme sallanabiliyor. Dönen: vertex'ler, üçgenler, eski indeksler."""
    inside = signed_distance(v, flame_v, flame_f) < 0.0
    if not inside.any():
        return v, f, np.arange(len(v))
    return _compact(v, f[~inside[f].any(axis=1)])


def hair_under(
    origins: np.ndarray, normals: np.ndarray, scene: Any, reach_out: float, reach_in: float
) -> RayHits:
    """Noktanın normali boyunca saç yüzeyi. İçe ve dışa ışın; ikisi de çarparsa yakın olanı. Çarpılan üçgenin normali
    noktanın normaline en az HIT_MIN_COS olmalı. Birimler origins'in birimi (reach'ler de)."""
    import open3d as o3d

    n = len(origins)
    rays = np.concatenate(
        [np.concatenate([origins, normals], axis=1), np.concatenate([origins, -normals], axis=1)]
    ).astype(np.float32)
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    t = ans["t_hit"].numpy().astype(np.float64).reshape(2, n)
    hn = ans["primitive_normals"].numpy().astype(np.float64).reshape(2, n, 3)
    ids = ans["primitive_ids"].numpy().astype(np.int64).reshape(2, n)
    uvs = ans["primitive_uvs"].numpy().astype(np.float64).reshape(2, n, 2)
    agree = np.einsum("kic,ic->ki", hn, normals) >= HIT_MIN_COS
    out_ok = agree[0] & (t[0] <= reach_out)
    in_ok = agree[1] & (t[1] <= reach_in)
    inward = in_ok & (~out_ok | (t[1] < t[0]))
    has = inward | out_ok
    step = np.where(inward, -t[1], np.where(out_ok, t[0], 0.0))
    q = origins + step[:, None] * normals
    k = inward.astype(np.int64)  # 0: dışa ışın, 1: içe
    rows = np.arange(n)
    n_h = hn[k, rows]
    s = np.where(has, np.einsum("ic,ic->i", n_h, origins - q), 0.0)
    tri = np.where(has, ids[k, rows], 0)
    uv = uvs[k, rows]
    bary = np.stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
    return RayHits(has, s, q, n_h, tri, np.where(has[:, None], bary, 0.0))


def _graph_laplacian(faces: np.ndarray, members: np.ndarray, n_verts: int) -> Any:
    """members (bool, V) alt çizgesinde tekbiçimli Laplace (V × V; dışarıdaki vertex'lerin satırı boş)."""
    import scipy.sparse as sp

    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = e[members[e[:, 0]] & members[e[:, 1]]]
    e = np.concatenate([e, e[:, ::-1]])
    adj = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_verts, n_verts)).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).reshape(-1)
    return sp.diags(deg) - adj


def harmonic_fill(
    faces: np.ndarray, known: np.ndarray, values: np.ndarray, unknown: np.ndarray, fallback: np.ndarray
) -> np.ndarray:
    """known (bool, V) vertex'lerindeki values'ı (V, C) unknown (bool, V) vertex'lerine harmonik taşır (alt çizge
    known ∪ unknown; öbür komşular Neumann). Bilinenle bağı olmayan parça fallback'e (C,) gider."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    out = np.array(values, np.float64, copy=True)
    u = np.flatnonzero(unknown)
    if not len(u):
        return out
    k = np.flatnonzero(known)
    L = _graph_laplacian(faces, known | unknown, len(values)).tocsr()
    Luu = L[u][:, u]
    Luk = L[u][:, k]
    eps = 1e-6  # kopuk parça için fallback'e çok zayıf çekim
    A = (Luu + eps * sp.identity(len(u))).tocsc()
    rhs = -(Luk @ out[k]) + eps * np.broadcast_to(np.asarray(fallback, np.float64), (len(u), out.shape[1]))
    out[u] = spla.splu(A).solve(np.ascontiguousarray(rhs))
    return out


def smooth_thickness(
    faces: np.ndarray, n_verts: int, weight: np.ndarray, target: np.ndarray, smoothing: float, fallback: float
) -> np.ndarray:
    """(V,) min Σ w (t − hedef)² + smoothing · Σ_kenar (t_i − t_j)². Hedefi olmayan parça fallback'e çok zayıf çekilir."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    eps = 1e-6
    w = np.asarray(weight, np.float64)
    A = (sp.diags(w + eps) + smoothing * _graph_laplacian(faces, np.ones(n_verts, bool), n_verts)).tocsc()
    rhs = w * np.asarray(target, np.float64) + eps * fallback
    return spla.splu(A).solve(rhs)


# ---------------------------------------------------------------- gözlenen saç


def brow_zone(points: np.ndarray, eye_centers: np.ndarray) -> np.ndarray:
    """(N,) bool: nokta kaş bölgesinde (bir gözün elipsinde, BROW_ZONE_RATIO içinde, şakak hariç). eye_centers: (E, 3)
    göz küresi merkezleri, kanonik çerçeve."""
    from app.pipeline.fitting.eyelids import MASK_SEMI_AXES_M

    zone = np.zeros(len(points), bool)
    for c in np.asarray(eye_centers, np.float64).reshape(-1, 3):
        d = np.asarray(points, np.float64) - c
        ratio = np.hypot(d[:, 0] / MASK_SEMI_AXES_M[0], d[:, 1] / MASK_SEMI_AXES_M[1])
        zone |= (ratio < BROW_ZONE_RATIO) & (d[:, 2] > BROW_ZONE_BACK_M)
    return zone


def _lab(colors: np.ndarray) -> np.ndarray:
    """(N, 3) uint8 sRGB → L*a*b*."""
    from app.eval.metrics import srgb_to_lab

    return srgb_to_lab(np.asarray(colors, np.float64).reshape(-1, 3) / 255.0)


def light_outliers(lightness: np.ndarray) -> np.ndarray:
    """(N,) bool: saç noktasının L*'ı saç dağılımından çok açık (silüet kenarında arka plan ya da ışık yansıması)."""
    if not len(lightness):
        return np.zeros(0, bool)
    med = float(np.median(lightness))
    mad = 1.4826 * float(np.median(np.abs(lightness - med)))
    return lightness > med + max(LIGHT_MIN_DELTA_L, LIGHT_MAD_K * mad)


def point_colors(targets: np.ndarray, points: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """(N, 3) uint8: hedefin VOTE_RADIUS_M içindeki en yakın VOTE_KNN noktasının ortalama rengi; yoksa en yakını."""
    from scipy.spatial import cKDTree

    if not len(points) or not len(targets):
        return np.zeros((len(targets), 3), np.uint8)
    tree = cKDTree(points)
    d, nn = tree.query(targets, k=min(VOTE_KNN, len(points)), distance_upper_bound=VOTE_RADIUS_M)
    d, nn = d.reshape(len(targets), -1), nn.reshape(len(targets), -1)
    ok = np.isfinite(d)
    col = np.asarray(colors, np.float64)[np.minimum(nn, len(points) - 1)]
    cnt = ok.sum(axis=1)
    out = (col * ok[:, :, None]).sum(axis=1) / np.maximum(cnt, 1)[:, None]
    lonely = cnt == 0
    if lonely.any():
        out[lonely] = np.asarray(colors, np.float64)[tree.query(targets[lonely], k=1)[1]]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def voxel_means(points: np.ndarray, colors: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Voksel başına ortalama nokta ve renk (uint8)."""
    if not len(points):
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    _, inv, cnt = np.unique(
        np.floor(points / size).astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    inv = inv.reshape(-1)
    p = np.zeros((len(cnt), 3))
    c = np.zeros((len(cnt), 3))
    np.add.at(p, inv, points)
    np.add.at(c, inv, np.asarray(colors, np.float64))
    return p / cnt[:, None], np.clip(np.round(c / cnt[:, None]), 0, 255).astype(np.uint8)


def column_data(
    origins: np.ndarray, normals: np.ndarray, centers: np.ndarray, points: np.ndarray, colors: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertex başına (origins, normals) normal çevresindeki COLUMN_RADIUS_M silindirde saç noktalarının yüksekliği
    (COLUMN_PERCENTILE yüzdeliği; yoksa NaN), o yüksekliğin COLUMN_COLOR_BAND_M içindeki noktaların (yoksa en
    yakınlarının) ortalama rengi ve geçerlilik. centers: adayların arandığı nokta (ışının çarpma noktası)."""
    from scipy.spatial import cKDTree

    n = len(origins)
    height = np.full(n, np.nan)
    col = np.zeros((n, 3))
    if not len(points) or not n:
        return height, col, np.zeros(n, bool)
    pts = np.asarray(points, np.float64)
    cols = np.asarray(colors, np.float64)
    for i, cand in enumerate(cKDTree(pts).query_ball_point(centers, COLUMN_QUERY_M)):
        if len(cand) < COLUMN_MIN_POINTS:
            continue
        d = pts[cand] - origins[i]
        h = d @ normals[i]
        sel = (
            (np.einsum("ij,ij->i", d, d) - h * h < COLUMN_RADIUS_M**2) & (h > -REACH_IN_M) & (h < REACH_OUT_M)
        )
        if int(sel.sum()) < COLUMN_MIN_POINTS:
            continue
        hs = h[sel]
        height[i] = float(np.percentile(hs, COLUMN_PERCENTILE))
        # İki katmanlı sütunda (noktaların bir kısmı alçakta, öbürü yüksekte) yükseklik aradaki boşluğa düşebilir ve bant
        # boş kalır: o zaman en yakın noktalar. NaN renk dolguyla görülmeyen saçın hepsini karartıyordu (Set A).
        off = np.abs(hs - height[i])
        col[i] = cols[cand][sel][off <= max(COLUMN_COLOR_BAND_M, float(off.min()))].mean(axis=0)
    return height, col, np.isfinite(height)


def surface_confidence(
    v: np.ndarray,
    f: np.ndarray,
    hair_points: np.ndarray,
    camera_centers: np.ndarray | None = None,
    edge_distance: np.ndarray | None = None,
) -> np.ndarray:
    """(N,) [0, 1] gözlenen saç vertex'inin güveni: cos²(en dik bakış) · σ0² / (σ0² + σ²) · smoothstep(taramanın
    bittiği kenara uzaklık / CONF_EDGE_M). En dik bakış: vertex normaliyle kamera merkezlerine yön arasındaki en küçük
    açı (kamera yoksa çarpan 1). σ: CONF_RADIUS_M içindeki saç noktalarının normal boyunca artığının 1,4826 · MAD'i;
    3'ten az nokta varsa güven 0. edge_distance yoksa kenar çarpanı 1."""
    from scipy.spatial import cKDTree

    v = np.asarray(v, np.float64)
    conf = np.ones(len(v))
    if not len(v):
        return conf
    n = _vertex_normals(v, f)
    if camera_centers is not None and len(camera_centers):
        best = np.full(len(v), -1.0)
        for c in np.asarray(camera_centers, np.float64).reshape(-1, 3):
            d = c - v
            best = np.maximum(
                best, np.einsum("ij,ij->i", d, n) / np.maximum(np.linalg.norm(d, axis=1), 1e-12)
            )
        conf *= np.clip(best, 0.0, 1.0) ** 2
    hp = np.asarray(hair_points, np.float64)
    if len(hp) < 3:
        return np.zeros(len(v))
    d, nn = cKDTree(hp).query(v, k=min(CONF_KNN, len(hp)), distance_upper_bound=CONF_RADIUS_M)
    d, nn = d.reshape(len(v), -1), nn.reshape(len(v), -1)
    ok = np.isfinite(d)
    sigma = np.full(len(v), np.inf)
    rows = np.flatnonzero(ok.sum(axis=1) >= 3)
    if len(rows):
        res = np.einsum("vkc,vc->vk", hp[np.minimum(nn[rows], len(hp) - 1)] - v[rows, None], n[rows])
        res = np.where(ok[rows], res, np.nan)
        med = np.nanmedian(res, axis=1)
        sigma[rows] = 1.4826 * np.nanmedian(np.abs(res - med[:, None]), axis=1)
    conf *= CONF_NOISE_M**2 / (CONF_NOISE_M**2 + sigma**2)
    if edge_distance is not None:
        conf *= _smoothstep(np.asarray(edge_distance, np.float64) / CONF_EDGE_M)
    return conf


def skin_evidence(points: np.ndarray, hair_vote: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """(M, 3) saçsız oylu ve rengi (a*, b*) deriye yakın tarama noktaları (SKIN_VOXEL_M vokselinde bir nokta). Deri
    rengi saçsız noktaların medyanı; silüet kenarının renksiz açık noktaları deri sayılmaz."""
    with np.errstate(invalid="ignore"):
        nonhair = np.isfinite(hair_vote) & (hair_vote < HAIR_VOTE_MIN)
    if not nonhair.any():
        return np.zeros((0, 3))
    pts = np.asarray(points, np.float64)[nonhair]
    ab = _lab(np.asarray(colors)[nonhair])[:, 1:]
    ref = np.median(ab, axis=0)
    limit = max(SKIN_AB_FLOOR, SKIN_AB_RATIO * float(np.linalg.norm(ref)))
    pts = pts[np.linalg.norm(ab - ref, axis=1) < limit]
    if not len(pts):
        return pts
    _, first = np.unique(np.floor(pts / SKIN_VOXEL_M).astype(np.int64), axis=0, return_index=True)
    return pts[np.sort(first)]


def observed_hair(
    poisson_path: Path,
    to_canonical: Callable[[np.ndarray], np.ndarray],
    points: np.ndarray,
    hair_vote: np.ndarray,
    colors: np.ndarray,
    eye_centers: np.ndarray,
    head_center: np.ndarray,
    camera_centers: np.ndarray | None = None,
    target_faces: int = TARGET_FACES,
) -> HairSurface:
    """Poisson yüzeyinin saç bölgesi, kanonik çerçevede. points: tarama noktaları (kanonik), hair_vote: (N,) saç oyu
    (NaN = oysuz), colors: (N, 3) uint8; eye_centers (E, 3) kaş bölgesi, head_center üçgen yönü denetimi için
    (oturtmadan, kanonik); camera_centers (C, 3) güvenin bakış açısı için (kanonik; yoksa bakılmaz)."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    t0 = time.perf_counter()
    mesh = o3d.io.read_triangle_mesh(str(poisson_path))
    if len(mesh.triangles) == 0:
        raise RuntimeError(f"Poisson yüzeyi boş ya da okunamadı: {poisson_path}")
    V = np.asarray(to_canonical(np.asarray(mesh.vertices, np.float64)), np.float64)
    T = np.asarray(mesh.triangles, np.int64)
    voted = np.isfinite(hair_vote)
    if not voted.any():
        raise RuntimeError("tarama noktalarında saç oyu yok")
    d, nn = cKDTree(points[voted]).query(V, k=VOTE_KNN, distance_upper_bound=VOTE_RADIUS_M)
    ok = np.isfinite(d)
    votes = hair_vote[voted]
    vote = np.where(ok, votes[np.minimum(nn, len(votes) - 1)], 0.0).sum(axis=1) / np.maximum(
        ok.sum(axis=1), 1
    )
    hair_f = (vote[T] >= HAIR_VOTE_MIN).all(axis=1)
    fh = T[hair_f]
    centers = V[fh].mean(axis=1)
    brow = brow_zone(centers, eye_centers)
    fh = fh[~brow]
    if not len(fh):
        raise RuntimeError("taramada saç yüzeyi bulunamadı")
    label = face_components(fh, len(V))
    _, inv = np.unique(label, return_inverse=True)
    piece_area = np.bincount(inv, face_areas(V, fh))
    fh = _keep_large_pieces(V, fh)
    hv, hf, _ = _compact(V, fh)
    full_area = float(face_areas(hv, hf).sum())
    simple = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(hv), o3d.utility.Vector3iVector(hf))
    if len(hf) > target_faces:
        simple = simple.simplify_quadric_decimation(target_faces)
    simple.remove_degenerate_triangles()
    simple.remove_duplicated_triangles()
    simple.remove_unreferenced_vertices()
    sv = np.asarray(simple.vertices, np.float64)
    sf = np.asarray(simple.triangles, np.int64)
    # Poisson üçgenleri tarama normaline göre yönlü (dışa); sadeleştirme yönü korur. Yine de baş merkezine göre denetle.
    center = np.asarray(head_center, np.float64).reshape(3)
    fn = np.cross(sv[sf[:, 1]] - sv[sf[:, 0]], sv[sf[:, 2]] - sv[sf[:, 0]])
    flipped = float(np.einsum("ij,ij->", fn, sv[sf].mean(axis=1) - center)) < 0.0
    if flipped:
        sf = sf[:, ::-1].copy()
    with np.errstate(invalid="ignore"):
        is_hair = voted & (hair_vote >= HAIR_VOTE_MIN)
    hair_pts = np.asarray(points, np.float64)[is_hair]
    hair_col = np.asarray(colors)[is_hair]
    light = light_outliers(_lab(hair_col)[:, 0])
    keep_pts, keep_col = hair_pts[~light], hair_col[~light]
    col = point_colors(sv, keep_pts, keep_col)
    vox_pts, vox_col = voxel_means(keep_pts, keep_col, SKIN_VOXEL_M)
    # taramanın bittiği kenar: Poisson'un budanmış sınırı (saç etiketinin sınırı değil: saç çizgisi ve renk deliği
    # yüzeyin ortasıdır)
    edge = V[_boundary_vertices(T)]
    edge_d = cKDTree(edge).query(sv, k=1)[0] if len(edge) else np.full(len(sv), np.inf)
    conf = surface_confidence(sv, sf, hair_pts, camera_centers, edge_d)
    skin = skin_evidence(points, hair_vote, colors)
    info = {
        "poisson_faces": len(T),
        "hair_faces": int(hair_f.sum()),
        "brow_faces_dropped": int(brow.sum()),
        "pieces": len(piece_area),
        "pieces_kept": int((piece_area >= MIN_PIECE_SHARE * piece_area.sum()).sum()),
        "area_cm2": round(full_area * 1e4, 1),
        "vertices": len(sv),
        "faces": len(sf),
        "flipped": flipped,
        "light_points_dropped": round(float(light.mean()), 4) if len(light) else 0.0,
        "hair_points": len(vox_pts),
        "confidence": [round(float(x), 3) for x in np.percentile(conf, [10, 50, 90])],
        "skin_points": len(skin),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    return HairSurface(sv, sf, col, info, conf, vox_pts, vox_col, skin)


# ---------------------------------------------------------------- başın arkası ve kulaklar


def ear_shift(ear: np.ndarray, skin_points: np.ndarray) -> np.ndarray | None:
    """(3,) kulağı (kepçenin dışa bakan vertex'leri) taramadaki yerine götüren öteleme, metre. Kırpılmış en yakın nokta
    eşlemesi, birkaç başlangıçtan en az artıklısı. Kulak taramada net değilse (az nokta, büyük artık) ya da yeri akla
    yatkın değilse None."""
    from itertools import product

    from scipy.spatial import cKDTree

    if not len(ear) or not len(skin_points):
        return None
    pts = np.asarray(skin_points, np.float64)
    pts = pts[np.linalg.norm(pts - ear.mean(axis=0), axis=1) < EAR_AROUND_M]
    if len(pts) < EAR_MIN_POINTS:
        return None
    tree = cKDTree(pts)
    n_keep = max(1, int(EAR_KEEP * len(ear)))
    best, best_residual, best_share = np.zeros(3), np.inf, 0.0
    for start in product((-0.006, 0.0, 0.006), (-0.01, 0.0, 0.01), (-0.012, -0.006, 0.0, 0.006, 0.012)):
        shift = np.array(start)
        for _ in range(60):
            d, nn = tree.query(ear + shift)
            near = np.argsort(d)[:n_keep]
            near = near[d[near] < EAR_REACH_M]
            if len(near) < 0.3 * len(ear):
                break
            step = (pts[nn[near]] - ear[near] - shift).mean(axis=0)
            shift += step
            if np.linalg.norm(step) < 2e-5:
                break
        d = np.minimum(tree.query(ear + shift)[0], EAR_REACH_M)
        residual = float(np.sort(d)[:n_keep].mean())
        if residual < best_residual:
            best, best_residual, best_share = shift, residual, float((d < EAR_NEAR_M).mean())
    clear = best_residual <= EAR_MAX_RESIDUAL_M and best_share >= EAR_MIN_SHARE
    return best if clear and np.linalg.norm(best) <= EAR_MAX_SHIFT_M else None


def tuck_scalp(
    surface: HairSurface, flame_vertices: np.ndarray, flame_faces: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Arkada gözlenen saçın içinde kaldığı kafa derisini saçın altına indirir, kulakları taramadaki yerine götürür.
    Dönen: (V, 3) vertex'lere eklenecek kayma (metre) ve rapor.

    En küçük kareler: min Σ w (n·u − hedef)² + bükülme · |Laplace(u)|². Bükülme TUCK_SMOOTHING'dir, pürüz kalırsa
    katları. Hedef, kafa derisinin gözlenen saçın TUCK_CLEARANCE_M altında olmasıdır (zaten altındaysa 0); ağırlığı saçın
    güveni. Kulak kepçesi tek parça öteler, biçimi bozulmaz: taramadaki yerine gider (ear_shift), kulak taramada net
    değilse komşu deriye uyar. Yüz, göz bölgesi, başın ön yarısı ve boynun altı tam 0 kayar. Kayma TUCK_MAX_M'yi aşarsa
    ValueError."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    from app.eval.likeness import REGIONS, flame_region_labels
    from app.pipeline.fitting.eyelids import EYEBALL_FIRST_VERTEX
    from app.pipeline.flame.model import load_flame_data

    data = load_flame_data()
    tmpl = data.v_template.astype(np.float64)
    fv = np.asarray(flame_vertices, np.float64)
    head_f = np.asarray(flame_faces, np.int64)
    head_f = head_f[(head_f < EYEBALL_FIRST_VERTEX).all(axis=1)]
    nv = len(fv)
    head = np.arange(nv) < EYEBALL_FIRST_VERTEX
    pinna = _pinna(tmpl, head_f)
    # kepçe bir halka çevresiyle birlikte tek parça öteler: kenarındaki ince üçgenler ters dönmesin
    ears = pinna | (head & (_adjacency(head_f, nv) @ pinna.astype(np.float64) > 0))
    face_ids = [REGIONS.index(r) for r in ("alin", "yanak", "burun", "dudak", "goz_cevresi")]
    face = np.isin(flame_region_labels(), face_ids) | _eye_region(tmpl, data.j_regressor)
    rel = fv - fv[head].mean(axis=0)
    az = np.abs(np.degrees(np.arctan2(rel[:, 0], rel[:, 2])))
    el = np.degrees(np.arctan2(rel[:, 1], np.hypot(rel[:, 0], rel[:, 2])))
    skin = head & ~face & ~ears

    # Hedef: normal boyunca gözlenen saçın yüksekliği (build_hair'deki kalınlık verisiyle aynı ölçü), yalnız içeri.
    normals = _vertex_normals(fv, head_f)
    hits = hair_under(fv, normals, _scene(surface.vertices, surface.faces), REACH_OUT_M, REACH_IN_M)
    rows = np.flatnonzero(hits.has & skin & (az > TUCK_DATA_AZ_DEG))
    height = -hits.s[rows]
    if surface.points is not None and len(rows):
        height, _, ok = column_data(
            fv[rows], normals[rows], hits.q[rows], surface.points, surface.point_colors
        )
        rows, height = rows[ok], height[ok]
    target = np.zeros(nv)
    target[rows] = np.minimum(height - TUCK_CLEARANCE_M, 0.0)
    left = tmpl[:, 0] > 0
    ear_goals: list[np.ndarray | None] = []
    for side, outward in ((left, 1.0), (~left, -1.0)):
        ear = fv[pinna & side & (outward * normals[:, 0] > 0.2)]
        ear_goals.append(None if surface.skin_points is None else ear_shift(ear, surface.skin_points))
    offset = np.zeros((nv, 3))
    smoothing = TUCK_SMOOTHING
    if target.any() or any(goal is not None for goal in ear_goals):
        conf = np.ones(len(surface.vertices)) if surface.confidence is None else surface.confidence
        obs_f = np.asarray(surface.faces, np.int64)
        weight = np.zeros(nv)
        weight[rows] = np.einsum("ij,ij->i", hits.bary[rows], np.asarray(conf)[obs_f[hits.tri[rows]]])
        free = skin & (az > TUCK_FREE_AZ_DEG) & (el > TUCK_FREE_MIN_EL_DEG)

        # Değişkenler: serbest vertex başına bir kayma, kulak başına bir öteleme. Öbür vertex'lerin satırı boş: 0 kayar.
        mover = np.full(nv, -1)
        n_free = int(free.sum())
        mover[free] = np.arange(n_free)
        mover[ears & left] = n_free
        mover[ears & ~left] = n_free + 1
        moving = np.flatnonzero(mover >= 0)
        expand = sp.coo_matrix(
            (np.ones(len(moving)), (moving, mover[moving])), shape=(nv, n_free + 2)
        ).tocsr()
        lap = _graph_laplacian(head_f, head, nv)
        lap = sp.diags(1.0 / np.maximum(np.asarray(lap.diagonal()), 1.0)) @ lap
        bend = lap @ expand
        along = sp.hstack([sp.diags(normals[:, k]) @ expand for k in range(3)]).tocsr()  # n·u
        hold = np.zeros(n_free + 2)
        goal_u = np.zeros((3, n_free + 2))
        for col, goal in enumerate(ear_goals, start=n_free):
            if goal is not None:
                hold[col] = EAR_WEIGHT
                goal_u[:, col] = goal
        data_lhs = along.T @ sp.diags(weight) @ along
        rhs = along.T @ (weight * target) + (hold * goal_u).ravel()
        for smoothing in TUCK_SMOOTHING * 2.0 ** np.arange(TUCK_SMOOTHING_ROUNDS):
            stiff = smoothing * (bend.T @ bend) + sp.diags(hold + 1e-5)  # verisiz yer çok zayıf 0'a
            u = spla.spsolve((data_lhs + sp.block_diag([stiff] * 3)).tocsc(), rhs).reshape(3, -1)
            offset = np.stack([expand @ u[k] for k in range(3)], axis=1)
            if np.linalg.norm(lap @ offset, axis=1).max() <= TUCK_MAX_ROUGH_M:
                break
    size = np.linalg.norm(offset, axis=1)
    if not size.max() <= TUCK_MAX_M:  # NaN da buraya düşer
        raise ValueError(f"arka kafa derisi kayması akla yatkın değil: en çok {size.max() * 1000:.1f} mm")
    info = {
        "tuck_max_mm": round(float(size.max()) * 1000.0, 1),
        "tuck_vertices": int((size > 5e-5).sum()),
        "tuck_smoothing": float(smoothing),
        "ear_shift_mm": [round(float(size[ears & side].max()) * 1000.0, 1) for side in (left, ~left)],
        "ear_from_scan": [goal is not None for goal in ear_goals],
    }
    return offset, info


# ---------------------------------------------------------------- saç katmanı


def _eye_region(template: np.ndarray, j_regressor: np.ndarray) -> np.ndarray:
    """(V,) bool şablonda göz bölgesi: iki gözün kapakları, çevresi ve göz küreleri."""
    from app.pipeline.fitting.eyelids import EYEBALL_FIRST_VERTEX, EYES, _ellipse

    region = np.zeros(len(template), bool)
    for eye in EYES:
        ratio, depth = _ellipse(template, j_regressor, eye)
        region |= (ratio < EYE_REGION_RATIO) & (depth > EYE_REGION_BACK_M)
    region[EYEBALL_FIRST_VERTEX:] = True
    return region


def _nape_height(hair_v: np.ndarray, center: np.ndarray, ear_low: float) -> tuple[float, str]:
    """Ense çizgisinin yüksekliği (y, m) ve kaynağı."""
    rel = hair_v - center
    az = np.abs(np.degrees(np.arctan2(rel[:, 0], rel[:, 2])))
    sel = (az >= NAPE_SECTOR_DEG[0]) & (az <= NAPE_SECTOR_DEG[1])
    if int(sel.sum()) >= NAPE_MIN_VERTICES:
        return float(np.percentile(hair_v[sel, 1], NAPE_PERCENTILE)), "observed"
    return float(ear_low), "ear"


def build_hair(
    surface: HairSurface,
    flame_vertices: np.ndarray,
    flame_faces: np.ndarray,
    margin: float = SCALP_MARGIN_M,
) -> HairMesh:
    """Gözlenen saç yüzeyi + oturtmanın kafası → kafa derisinin üstünde düzgün saç katmanı (HairMesh). Hepsi kanonik
    çerçeve, metre."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    from app.eval.likeness import REGIONS, flame_region_labels
    from app.pipeline.fitting.eyelids import EYEBALL_FIRST_VERTEX
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.texture.projection import flame_ear_region

    t0 = time.perf_counter()
    fv = np.asarray(flame_vertices, np.float64)
    head_f = np.asarray(flame_faces, np.int64)
    head_f = head_f[(head_f < EYEBALL_FIRST_VERTEX).all(axis=1)]
    nv = len(fv)
    head = np.zeros(nv, bool)
    head[:EYEBALL_FIRST_VERTEX] = True
    obs_v = np.asarray(surface.vertices, np.float64)
    obs_f = np.asarray(surface.faces, np.int64)
    n_obs = len(obs_v)
    conf = np.ones(n_obs) if surface.confidence is None else np.asarray(surface.confidence, np.float64)
    skin_pts = (
        np.zeros((0, 3)) if surface.skin_points is None else np.asarray(surface.skin_points, np.float64)
    )
    obs_colors = np.asarray(surface.colors, np.float64)

    # 1. Bölgeler (şablonda, vertex indeksiyle): yüz, çene, göz, kulak. Gözlenen saç kulakta yalnız kepçeye değen
    #    üçgenlerde kesilir (_pinna); görülmeyen dolgu bütün kulak kutusuna (flame_ear_region > 0) girmez.
    data = load_flame_data()
    tmpl = data.v_template.astype(np.float64)
    labels = flame_region_labels()
    face_like = np.isin(labels, [REGIONS.index(r) for r in ("yanak", "burun", "dudak", "goz_cevresi")])
    chin = (np.abs(tmpl[:, 0]) < 0.035) & (tmpl[:, 1] < -0.058) & (tmpl[:, 1] >= -0.09) & (tmpl[:, 2] > 0.02)
    ear_w = np.asarray(flame_ear_region(tmpl), np.float64)
    pinna = _pinna(tmpl, head_f)
    eyes = _eye_region(tmpl, data.j_regressor)
    base_hard = face_like | chin | eyes | ~head
    hard_obs = base_hard.astype(np.float64)
    hard_fill = (base_hard | (ear_w > 0.0)).astype(np.float64)
    center = fv[head].mean(axis=0)
    ear_v = fv[(ear_w > 0.0) & head]
    nape_y, nape_source = _nape_height(
        obs_v, center, float(ear_v[:, 1].min()) if len(ear_v) else center[1] - 0.05
    )
    ear_z = float(ear_v[:, 2].mean()) if len(ear_v) else float(center[2])
    brow_y = float(fv[eyes & head, 1].max()) if (eyes & head).any() else float(center[1])

    # 2. Kafa derisi bölgesi: gözlenen saçın altındaki ya da dolguya açık FLAME vertex'lerine değen üçgenler, Loop.
    obs_scene = _scene(obs_v, obs_f)
    flame_hits = hair_under(fv, _vertex_normals(fv, head_f), obs_scene, REACH_OUT_M, REACH_IN_M)
    seed = head & (
        (flame_hits.has & (hard_obs < 0.5) & ~pinna)
        | ((hard_fill < 0.5) & (fv[:, 1] >= nape_y - SHELL_FRONT_MARGIN_M))
    )
    region_f = head_f[seed[head_f].any(axis=1)]
    if not len(region_f):
        raise RuntimeError("saç katmanı için kafa derisi bölgesi boş")
    rv, rf, _ = _compact(fv, region_f)
    sub = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(rv), o3d.utility.Vector3iVector(rf))
    if CAP_SUBDIVISIONS:
        # Open3D sınır kenarında yanlış "manifold değil" uyarısı basıyor (çıktı manifold, Set A'da denetlendi)
        with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
            sub = sub.subdivide_loop(CAP_SUBDIVISIONS)
    bv = np.asarray(sub.vertices, np.float64)
    bf = np.asarray(sub.triangles, np.int64)
    bn = _vertex_normals(bv, bf)
    # FLAME'e bağ: en yakın üçgende barisentrik → bölge ağırlıkları
    ans = _scene(fv, head_f).compute_closest_points(o3d.core.Tensor(bv.astype(np.float32)))
    near_f = head_f[ans["primitive_ids"].numpy().astype(np.int64)]
    uv = ans["primitive_uvs"].numpy().astype(np.float64)
    bary = np.stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)

    def at_flame(x: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", bary, x[near_f])

    obs_ok = (at_flame(hard_obs) < 0.5) & ~pinna[near_f].any(axis=1)
    fill_ok = (
        (at_flame(hard_fill) < 0.5)
        & (bv[:, 1] >= nape_y)
        & ((bv[:, 2] <= ear_z + SHELL_FRONT_MARGIN_M) | (bv[:, 1] >= brow_y))
    )

    # 3. Katman: gözlenen saçın altı + deri kanıtı olmayan görülmeyen kafa derisi.
    hits = hair_under(bv, bn, obs_scene, REACH_OUT_M, REACH_IN_M)
    observed = hits.has & obs_ok
    skin = (
        cKDTree(skin_pts).query(bv, k=1, distance_upper_bound=SKIN_SUPPORT_M)[0] < SKIN_SUPPORT_M
        if len(skin_pts)
        else np.zeros(len(bv), bool)
    )
    member = observed | (fill_ok & ~skin)
    cap_f = _keep_large_pieces(bv, bf[member[bf].all(axis=1)])
    if not len(cap_f):
        raise RuntimeError("saç katmanı boş")
    base_v, cap_f, used = _compact(bv, cap_f)
    cap_n = bn[used]
    nc = len(used)
    has = observed[used]
    hit_tri = obs_f[hits.tri[used]]
    hit_bary = hits.bary[used]
    weight = np.where(has, np.einsum("ij,ij->i", hit_bary, conf[hit_tri]), 0.0)
    # kalınlık ve renk: normal çevresindeki saç noktaları; nokta yoksa ilk çarpma ve gözlenen yüzeyin rengi
    thick_data = np.maximum(-hits.s[used], 0.0)
    values = np.zeros((nc, 3))
    known = np.zeros(nc, bool)
    rows = np.flatnonzero(has)
    if surface.points is not None and len(surface.points) and len(rows):
        height, col_pts, ok_pts = column_data(
            base_v[rows], cap_n[rows], hits.q[used][rows], surface.points, surface.point_colors
        )
        thick_data[rows[ok_pts]] = np.maximum(height[ok_pts], 0.0)
        values[rows[ok_pts]] = col_pts[ok_pts]
        known[rows[ok_pts]] = True
        weight[rows[~ok_pts]] *= 0.5  # yalnız ilk çarpma: iç kıvrımda olabilir
    else:
        values[rows] = np.einsum("ik,ikc->ic", hit_bary[rows], obs_colors[hit_tri[rows]])
        known[rows] = True

    # 4. Kalınlık zarı. Verisiz sınır vertex'inde hedef: komşusu ense çizgisinin altında kalan ensedir
    #    (SHELL_NAPE_THICKNESS_M), öbürü dolgunun ucu (margin). Verili sınır (saç çizgisi) veriyle kalır.
    in_cap = np.zeros(len(bv), bool)
    in_cap[used] = True
    below_nape = (~in_cap & (bv[:, 1] < nape_y)).astype(np.float64)
    nape_edge = np.zeros(nc, bool)
    edge_all = _boundary_vertices(cap_f)
    bnd = edge_all[~has[edge_all]]
    nape_edge[bnd] = (_adjacency(bf, len(bv))[used[bnd]] @ below_nape) > 0
    edge_target = np.where(nape_edge, SHELL_NAPE_THICKNESS_M, margin)
    w_total = weight.copy()
    target = weight * thick_data
    w_total[bnd] += EDGE_WEIGHT
    target[bnd] += EDGE_WEIGHT * edge_target[bnd]
    fallback = float(np.median(thick_data[has])) if has.any() else 0.005
    thick = smooth_thickness(
        cap_f,
        nc,
        w_total,
        np.where(w_total > 0, target / np.maximum(w_total, 1e-12), 0.0),
        SMOOTHING,
        fallback,
    )
    edge_d = _distance_to_boundary(base_v, cap_f, EDGE_TAPER_M)
    thick = margin + np.maximum(thick - margin, 0.0) * _smoothstep(edge_d / EDGE_TAPER_M)
    hair_v = base_v + thick[:, None] * cap_n

    # 5. Renk: verisi olmayan yer harmonik dolar.
    fallback_c = np.median(values[known], axis=0) if known.any() else np.full(3, 60.0)
    col = harmonic_fill(cap_f, known, values, ~known, fallback_c)

    # 6. Son denetim: kafa derisinin margin'den yakınına inen vertex (Loop yüzeyi FLAME'in içbükey yerinde dışında
    #    kalabilir) itilir; itme sallanırsa ona değen üçgen atılır.
    hair_v, push = push_out(hair_v, fv, head_f, margin)
    hair_v, cap_f2, kept = _drop_inside(hair_v, cap_f, fv, head_f)
    col = col[kept]
    final_sd = signed_distance(hair_v, fv, head_f)
    confident = has & (weight > 0.3)
    info = {
        **{f"observed_{k}": v for k, v in surface.info.items() if k in ("vertices", "faces", "area_cm2")},
        "observed_inside_share": round(
            float(np.mean(signed_distance(obs_v, fv, head_f) < -PUSH_TOLERANCE)), 4
        ),
        "cap_vertices": nc,
        "data_share": round(float(has.mean()), 4),
        "confident_share": round(float(confident.mean()), 4),
        "fit_confident_mm": [
            round(float(x) * 1000.0, 2)
            for x in np.percentile(np.abs(thick - thick_data)[confident], [50, 90])
        ]
        if confident.any()
        else [],
        "thickness_mm": [round(float(x) * 1000.0, 1) for x in np.percentile(thick, [10, 50, 90])],
        "edge_thickness_mm": [
            round(float(x) * 1000.0, 1) for x in np.percentile(thick[edge_all], [10, 50, 90])
        ],
        "edge_data_mm": [
            round(float(x) * 1000.0, 1)
            for x in np.percentile(thick_data[edge_all[has[edge_all]]], [10, 50, 90])
        ]
        if has[edge_all].any()
        else [],
        "color_filled_share": round(float(1.0 - known.mean()), 4),
        "nape_y_mm": round(nape_y * 1000.0, 1),
        "nape_source": nape_source,
        "pushed_vertices": int((push > 0).sum()),
        "dropped_inside_vertices": int(nc - len(kept)),
        "inside_share": round(float(np.mean(final_sd < 0.0)), 4),
        "min_clearance_mm": round(float(final_sd.min()) * 1000.0, 2),
        "vertices": len(hair_v),
        "faces": len(cap_f2),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    return HairMesh(
        vertices=hair_v.astype(np.float32),
        faces=cap_f2,
        colors=np.clip(np.round(col), 0, 255).astype(np.uint8),
        info=info,
    )


def scan_hair(work: Path, flame_vertices: np.ndarray, flame_faces: np.ndarray) -> HairMesh:
    """Hazır tarama iş klasörü + oturtmanın kafası → saç katmanı ve kafanın arkasıyla kulakların kayması (head_offset);
    kanonik çerçeve, metre. Verilen vertex'ler değişmez. Tarama okunamazsa, bu kafaya hizalanamazsa, saç bulunamazsa ya
    da kayma akla yatkın değilse istisna.

    İş klasöründe gereken: sparse_txt/ (poz modeli), images/, dense/head.ply, dense/fused.ply.vis (dense/head_index.npy
    yazılmamış eski taramada dense/fused.ply de) ve dense/head_poisson.ply. Üçgenlenmiş yüz noktaları ve saç maskeleri
    yoksa üretilip iş klasörüne yazılır."""
    from app.pipeline.fitting.eyelids import EYE_JOINT, EYEBALL_FIRST_VERTEX, EYES
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.scan.align import align_landmarks, scan_landmarks_cached
    from app.pipeline.scan.dense import read_text_model
    from app.pipeline.scan.points import load_scan_points

    t0 = time.perf_counter()
    work = Path(work)
    v = np.asarray(flame_vertices, np.float64)
    f = np.asarray(flame_faces, np.int64)
    cams = read_text_model(work / "sparse_txt")
    al = align_landmarks(scan_landmarks_cached(work, cams), v, f)
    if not al.residual_mm <= SCAN_ALIGN_MAX_RESIDUAL_MM:
        raise ValueError(f"tarama kafaya hizalanamadı: yüz noktası artığı {al.residual_mm:.2f} mm")
    scan = load_scan_points(work, cams)
    if scan.colors is None:
        raise RuntimeError("tarama noktalarında renk yok")
    joints = np.asarray(load_flame_data().j_regressor, np.float64) @ v
    surface = observed_hair(
        work / "dense" / POISSON_FILE,
        al.apply,
        al.apply(scan.points),
        scan.hair,
        scan.colors,
        eye_centers=np.stack([joints[EYE_JOINT[eye]] for eye in EYES]),
        head_center=v[:EYEBALL_FIRST_VERTEX].mean(axis=0),
        camera_centers=al.apply(np.stack([-c.R.T @ c.t for c in cams])),
    )
    offset, tuck = tuck_scalp(surface, v, f)
    hair = build_hair(surface, v + offset, f)
    hair.head_offset = offset
    hair.info.update(tuck)
    hair.info["align_residual_mm"] = round(al.residual_mm, 2)
    hair.info["seconds_total"] = round(time.perf_counter() - t0, 2)
    return hair


def tone_colors(colors: np.ndarray, curve: Any) -> np.ndarray:
    """(N, 3) uint8 video tonundaki renkleri dokunun ton eğrisiyle (texture/blending.ToneCurve) fotoğraf tonuna
    getirir; eğri yoksa ya da kimlikse aynen."""
    if curve is None or getattr(curve, "is_identity", True) or not len(colors):
        return colors
    from app.pipeline.texture.blending import apply_tone

    return apply_tone(np.asarray(colors, np.uint8).reshape(-1, 1, 3), curve).reshape(-1, 3)
