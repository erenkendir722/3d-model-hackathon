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
   yetmez: orada saç zaten en ince hâlindeydi. Kulaklar taramadaki yerlerine ve biçimlerine gider (ears.fit_ears).
4. Katman (build_hair):
     - FLAME'in kafa derisi bölgesi Loop ile inceltilir. Normali gözlenen saça çarpan vertex'te kalınlık verisi, normal
       çevresindeki saç noktalarının yüksekliğidir (COLUMN_PERCENTILE; Poisson'un buruşuk yerinde ilk çarpma iç
       kıvrımda kalıyordu); ağırlığı çarpma noktasındaki güvendir. Saç çizgisinin yakınında yükseklik modelin değil
       taramanın derisinden ölçülür (_skin_gap): modelin alnı içerideyse katman o kadar yüksek bir basamakla başlamaz,
     - katman: gözlenen saçın altı ve deri kanıtı olmayan görülmeyen kafa derisi (ense çizgisinin üstü; kulakların
       gerisi ya da kaş hizasının üstü). Yüz, göz ve kulak bölgesi dışarıda,
     - saç çizgisi (_edge_probability): bu bölgenin sınırı çevresinde karelerin saç maskesinin 0,5 eğrisi. Katman
       çizginin EDGE_BAND_M dışına taşar, orada kafa derisine iner ve saydamlaşır: kenar altındaki yüz dokusuna karışır,
     - kalınlık zarı: veri (güvenle) + komşu farkı (SMOOTHING) + taranmamış kenarda hedef (SHELL_EDGE_THICKNESS_M). İyi
       görülen yanlarda taramanın şekli kalır, tepe ve arka düzleşir, görülmeyen yer kenardan dolar. Saç kafadan ayrılıp
       sarkamaz (Set A'da gerek yok: en kalın yer 15 mm),
     - kafa derisinin yine de içinde kalan saç: katman orada en ince hâlinde (SCALP_MARGIN_M) kafa derisini izler,
     - son denetim: saç vertex'lerinin kafa derisine işaretli uzaklığı (rapor: içeride kalan pay, en yakın).
Rengi doku aşamasında karelerden gelir (hair_texture.py). Vertex rengi yalnız yedektir (HairMesh.opaque): taramanın nokta
renkleri, dokunun video ton eğrisiyle fotoğraf tonuna getirilir (tone_colors).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from app.pipeline.parallel import rowwise
from app.pipeline.scan.points import HAIR_VOTE_MIN

if TYPE_CHECKING:
    from app.pipeline.scan.ears import EarFit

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
NEIGHBOR_BLOCK = 512  # vertex başına komşu arayan adımlar bu kadar vertex'lik parçalarda (parallel.rowwise): gür saçta
# vertex başına binlerce aday nokta olur, hepsi birden belleğe alınmaz
SHELL_EDGE_THICKNESS_M = 0.0015  # taranmamış yerde katmanın kenardaki kalınlığı (ense çizgisi: saç orada incelir)
# Ense çizgisi: kulak arkasında (baş merkezinden yön; 0 ön, ±180 arka) gözlenen saçın en altı. Yeterli saç yoksa
# kulak bölgesinin alt sınırı.
NAPE_SECTOR_DEG = (100.0, 170.0)
NAPE_PERCENTILE = 2.0
NAPE_MIN_VERTICES = 50
# Görülmeyen dolgu yalnız kulakların gerisinde (koronal düzlem + pay) ya da kaş hizasının üstünde: çene altı ve boyun
# önü görülmese de saç değildir.
SHELL_FRONT_MARGIN_M = 0.01
CAP_SUBDIVISIONS = 2  # Loop: FLAME'in kafa derisi üçgeni (kenar 10–15 mm) → ~3,5 mm
CAP_RINGS = 2  # saç çizgisinin dışındaki şerit için kafa derisi bölgesine eklenen FLAME halkası
# Kulak kepçesi (şablonda): kulak kutusunda (texture.projection.flame_ear_region > 0,5) ve en uzun kenarı bundan kısa
# vertex'ler (830). Kutunun geri kalanı kulağın arkası ve üstündeki kafa yanıdır (seyrek örgü): orada saç olabilir.
PINNA_MAX_EDGE_M = 0.006
# Kalınlık zarı: kenar başına (t_i − t_j)² ağırlığı. Güveni w olan veri ~h·√(1,5·SMOOTHING / w) ölçeğinde düzleşir
# (h kenar uzunluğu): Set A'da yanlarda ~6 mm, tepe ve sırtta ~25 mm.
SMOOTHING = 3.75
EDGE_WEIGHT = 1.0  # taranmamış kenarda SHELL_EDGE_THICKNESS_M'nin ağırlığı (veri en çok 1)
# Saç çizgisi (hairline). Üyelik sınırı üçgen kenarlarından geçiyordu: köşelerin %46'sı keskin, çizgi 2,7 mm'ye kadar
# testere dişi. Şimdi çizgi, sınırın EDGE_MASK_M çevresinde karelerin saç maskesinden (views.hair_probability), gerisinde
# üyelikten gelen olasılığın yüzeyde EDGE_SMOOTH_M yumuşatılmış 0,5 eğrisidir. Katman çizginin EDGE_BAND_M dışına
# kadar sürer ve EDGE_FADE_M'de saydamlaşır; açık sınırda da (kulak, göz çevresi) EDGE_RIM_M'de saydamdır.
EDGE_MASK_M = 0.012
EDGE_SMOOTH_M = 0.0025
EDGE_BAND_M = 0.008
EDGE_FADE_M = 0.006
EDGE_RIM_M = 0.003
EDGE_MARGIN_M = 0.0003  # şeridin ucunda kafa derisinden yükseklik; içeride SCALP_MARGIN_M
EDGE_SPLITS = 2  # saydamlığın değiştiği yerde kenarlar bu kadar kez ikiye bölünür: 3,5 → ~0,9 mm
# Kalınlık, çizgiye bu işaretli uzaklıklar arasında (+ dışarısı) tamdan EDGE_MARGIN_M'ye iner. (−5, 3) mm'de saç alnın
# üstünde siperlik gibi çıkıyordu (Eren, 23 Aralık): çizginin 3–5 mm içinde 11 mm yükseklik, 59° eğim. (−12, 2) mm ve
# taramanın derisinden ölçülen kalınlıkla 4,6 mm ve 45°. Saç çizgisinin fotoğraftan sapması yeni çekimde aynı (1,4 mm),
# eskisinde 1,9 → 2,3 mm; daha uzun geçişte (−16) çizgi bozuluyor.
EDGE_RAMP_M = (-0.012, 0.002)
# Saçın kalınlığı modelin değil taramanın derisinden ölçülür (_skin_gap). Kaşların üstünde yüz noktası yoktur, modelin alnı
# tahmindir: Eren'in iki çekiminde taramadaki alnın 2–5 mm içindeydi (yan fotoğrafların silüeti de aynısını söylüyor) ve
# saç, çizgide o kadar yüksek bir basamakla başlıyordu. Fark saç çizgisinin dışındaki deride (SKIN_COLUMN_M silindirinde,
# normali uyan en az SKIN_MIN_POINTS noktanın medyanı, en çok SKIN_REACH_M) ölçülür, saçın altında SKIN_GAP_FADE_M'de söner.
SKIN_COLUMN_M = 0.003
SKIN_MIN_COS = 0.5
SKIN_MIN_POINTS = 5
SKIN_REACH_M = 0.008
SKIN_GAP_SMOOTH_M = 0.005
SKIN_GAP_FADE_M = 0.025
# Başın arkasını içeri alma (tuck_scalp). Yön baş merkezinden: 0 ön, 180 arka. Veri TUCK_DATA_AZ_DEG'in gerisinden gelir;
# TUCK_FREE_AZ_DEG'den öndeki her şey ve TUCK_FREE_MIN_EL_DEG'in altındaki boyun sabittir. Kulak kepçesi 112–130°'de.
TUCK_CLEARANCE_M = 0.0015  # kafa derisi gözlenen saçın en az bu kadar altına iner
TUCK_DATA_AZ_DEG = 95.0
TUCK_FREE_AZ_DEG = 80.0
TUCK_FREE_MIN_EL_DEG = -70.0  # kulak 10 mm kayınca −40'ta boyunda 1–1,4 mm'lik basamak kalıyordu
# Boyunda saç verisi yoktur ve bükülme doğrusal uzatmayı serbest bırakır: ağırlık bu yükseklikler arasında 0'dan
# TUCK_NECK_HOLD'a çıkarak boynu yerinde tutar. Yokken Set A'da ense fotoğraf silüetinden 3,3 mm sapıyordu, şimdi 1,0.
TUCK_NECK_EL_DEG = (-10.0, -50.0)
TUCK_NECK_HOLD = 0.1
# Taranmamış yer yerinde tutulmaz, komşusunun kaymasını yumuşakça sürdürür. Set A'da arkanın ortası taranmamıştı ve
# "profilde silüete uyuyor" diye tutuluyordu; o ölçüde ±90° kameralar ~12° yanlıştı. Gerçek kameralarla (fotoğraflar
# taramanın içine yerleştirildi) orta, fotoğraf silüetinin 11–15 mm dışında; bırakılınca ~6 mm, başın arkası da
# taranınca (ikinci çekim) ~1 mm içinde.
# Bükülme: kaymanın, komşuların doğrusal tahmininden sapması (linear_deviation). Düz Laplace, kulağın ince üçgenlerinden
# derinin iri üçgenlerine geçerken düzgün gerilmeyi de cezalandırıyordu: kulak çevresinde kat açısının değişimi (p95)
# 14–15°'den 10°'ye, saç verisinden sapma (Set A) 2,7'den 2,2 mm'ye indi. Pürüz TUCK_MAX_ROUGH_M'yi aşarsa ağırlık ikiye
# katlanıp yeniden çözülür. Set A'da ağırlık 5 iken 2 sivri kalıyor, sağ köşe fotoğraf silüetinin ~3 mm içine giriyordu.
TUCK_SMOOTHING = 40.0
TUCK_SMOOTHING_ROUNDS = 4
TUCK_MAX_ROUGH_M = 0.0007
# Kulağın kökü (ears.ROOT_M: arkadaki oluk) oturan yerine bu ağırlıkla bağlıdır (saç verisi 1). Sabit tutulunca kulakla
# derinin arasında 1,1–1,4 mm'lik pürüzler kalıyordu; 3 ile en çok 0,8 mm. Üçgen ters dönerse sıradaki, daha sıkısı.
TUCK_ROOT_WEIGHTS = (3.0, 30.0, 300.0)
# Bundan büyük kayma akla yatkın değil: saç kullanılmaz. FLAME nüfusunda kafa boyunun (glabella–arka) std'si 7,5 mm.
TUCK_MAX_M = 0.025
PUSH_ROUNDS = 4  # son denetimde itme: tur başına en yakın üçgen yeniden bulunur
BESIDE_M = 4e-3  # katmanın en yakın yeri noktanın yanına bundan uzaksa nokta katmanın altında değildir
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
    skin_normals: np.ndarray | None = None  # (M, 3) birim, dışa bakan; None: yok (kulak oturtulmaz)
    ears: list[EarFit] | None = None  # kulaklar önceden oturtulduysa (observed_hair); None: tuck_scalp oturtur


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
    alpha: np.ndarray | None = None  # (N,) float32 [0, 1]: saç çizgisinin dışında 0'a iner; None: opak
    line_distance: np.ndarray | None = None  # (N,) metre: saç çizgisine yüzey üzerinden uzaklık, + dışarıda (deri)
    # Doku aşaması doldurur (hair_texture.texture_hair); None: vertex rengi
    uvs: np.ndarray | None = None  # (N, 2) float32, glTF kuralı
    texture_jpeg: bytes | None = None
    # Dokunun kaynağı: taramanın iş klasörü ve kareleri (views.ScanView). None: doku yapılamaz
    scan: tuple[Path, list[Any]] | None = None

    def opaque(self) -> HairMesh:
        """Dokusuz yedek: vertex renkli, opak katman. Saç çizgisinin dışındaki saydam şerit kesilir."""
        if self.alpha is None:
            return self
        keep = (self.alpha[self.faces] >= 0.5).all(axis=1)
        v, f, used = _compact(self.vertices, self.faces[keep])
        return HairMesh(v, f, self.colors[used], self.info, self.head_offset)

    def distance_to_line(self, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """(K,) metre: kafanın yüzeyindeki noktanın (normals: kafanınki) saç çizgisine uzaklığı, + dışarıda (deri).
        Katmanın kenarından ötede uzaklık büyüyerek sürer."""
        import open3d as o3d

        assert self.line_distance is not None
        p = np.asarray(points, np.float32)
        ans = _scene(self.vertices, self.faces).compute_closest_points(o3d.core.Tensor(p))
        uv = ans["primitive_uvs"].numpy()
        corners = np.asarray(self.faces)[ans["primitive_ids"].numpy().astype(np.int64)]
        bary = np.stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
        line = np.einsum("ij,ij->i", bary, np.asarray(self.line_distance, np.float64)[corners])
        up = ans["points"].numpy() - p
        aside = np.linalg.norm(up - np.einsum("ij,ij->i", up, normals)[:, None] * normals, axis=1)
        return line + np.maximum(aside - BESIDE_M, 0.0)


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


def _surface_distance(
    v: np.ndarray, f: np.ndarray, sources: np.ndarray, limit: float, start: np.ndarray | None = None
) -> np.ndarray:
    """(N,) yüzey üzerinden (kenar uzunluklarıyla) en yakın kaynak vertex'e uzaklık, en çok limit. start: kaynakların
    başlangıç uzaklığı (yoksa 0)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    n = len(v)
    src = np.asarray(sources, np.int64)
    if not len(src):
        return np.full(n, limit)
    e = _edges(f)
    # Ek düğüm n: her kaynağa başlangıç uzaklığı kadar kenar (0 seyrek çizgede kenar sayılmaz)
    first = np.zeros(len(src)) if start is None else np.asarray(start, np.float64)
    w = np.concatenate([np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1), np.maximum(first, 1e-12)])
    rows = np.concatenate([e[:, 0], np.full(len(src), n)])
    g = sp.coo_matrix((w, (rows, np.concatenate([e[:, 1], src]))), shape=(n + 1, n + 1)).tocsr()
    d = dijkstra(g, directed=False, indices=n, limit=limit)[:n]
    return np.minimum(np.asarray(d, np.float64), limit)


def _signed_line_distance(v: np.ndarray, f: np.ndarray, u: np.ndarray, limit: float) -> np.ndarray:
    """(N,) vertex alanı u'nun 0,5 eğrisine yüzey üzerinden uzaklık (metre, − u > 0,5 tarafında), en çok limit."""
    e = _edges(f)
    a, b = e[:, 0], e[:, 1]
    cross = (u[a] >= 0.5) != (u[b] >= 0.5)
    a, b = a[cross], b[cross]
    length = np.linalg.norm(v[a] - v[b], axis=1)
    at = np.abs(u[a] - 0.5) / np.maximum(np.abs(u[a] - u[b]), 1e-12)  # eğri kenarı a'dan bu oranda keser
    start = np.full(len(v), np.inf)
    np.minimum.at(start, a, at * length)
    np.minimum.at(start, b, (1.0 - at) * length)
    src = np.flatnonzero(np.isfinite(start))
    d = _surface_distance(v, f, src, limit, start[src])
    return np.where(u >= 0.5, -d, d)


def _smooth_on_surface(
    v: np.ndarray, f: np.ndarray, x: np.ndarray, scale: float, weight: np.ndarray | None = None
) -> np.ndarray:
    """Vertex alanını (N,) ya da (N, C) yüzeyde ~scale metre yayılımla yumuşatır. weight: verinin güveni (yoksa 1);
    ağırlığı 0 olan yer çevresinden dolar."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    e = _edges(f)
    h2 = np.maximum(((v[e[:, 0]] - v[e[:, 1]]) ** 2).sum(axis=1), 1e-12)
    # Altı komşulu düzgün üçgen örgüde Σ_j (u_j − u_i) / h² = 1,5 Δu
    adj = sp.coo_matrix((1.0 / (1.5 * h2), (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr()
    adj = adj + adj.T
    lap = sp.diags(np.asarray(adj.sum(axis=1)).reshape(-1)) - adj
    w = np.ones(len(v)) if weight is None else np.asarray(weight, np.float64)
    rhs = w * x if x.ndim == 1 else w[:, None] * x
    return spla.splu((sp.diags(w + 1e-9) + 0.5 * scale**2 * lap).tocsc()).solve(np.ascontiguousarray(rhs))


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
    points: np.ndarray, v: np.ndarray, f: np.ndarray, margin: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mesh'in margin'den (skaler ya da nokta başına) yakınındaki ya da içindeki noktaları en yakın üçgenin normali
    boyunca margin'e iter. Tur başına yeniden ölçülür (içbükey yerde en yakın üçgen değişir). Dönen: itilmiş noktalar
    ve nokta başına toplam itme (birim mesh'in)."""
    import open3d as o3d

    out = np.array(points, np.float64, copy=True)
    margin = np.broadcast_to(np.asarray(margin, np.float64), (len(out),))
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
        step = margin[need] - sd[need]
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


def linear_deviation(v: np.ndarray, f: np.ndarray) -> Any:
    """(V × V) seyrek: değerin, komşularının teğet düzlemdeki doğrusal tahmininden farkı. Doğrusal alanda 0'dır (düzgün
    gerilme pürüz sayılmaz); f'de olmayan vertex'in satırı boş."""
    import scipy.sparse as sp

    nv = len(v)
    e = _edges(f)
    i, j = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    n = _vertex_normals(v, f)
    axis = np.where(np.abs(n[:, [0]]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t1 = np.cross(n, axis)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
    t2 = np.cross(n, t1)
    d = v[j] - v[i]
    row = np.stack([np.ones(len(i)), (d * t1[i]).sum(axis=1), (d * t2[i]).sum(axis=1)], axis=1)
    normal = np.zeros((nv, 3, 3))
    np.add.at(normal, i, row[:, :, None] * row[:, None, :])
    ridge = 0.02 * (normal[:, 1, 1] + normal[:, 2, 2])  # komşusu az ya da bir doğrudaki vertex'te eğim 0'a yaklaşır
    normal[:, 1, 1] += ridge
    normal[:, 2, 2] += ridge
    has = normal[:, 0, 0] > 0
    normal[~has] = np.eye(3)
    weight = np.einsum("ij,ij->i", np.linalg.inv(normal)[i, 0], row)
    return (sp.diags(has.astype(np.float64)) - sp.coo_matrix((weight, (i, j)), shape=(nv, nv))).tocsr()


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
    d, nn = tree.query(targets, k=min(VOTE_KNN, len(points)), distance_upper_bound=VOTE_RADIUS_M, workers=-1)
    d, nn = d.reshape(len(targets), -1), nn.reshape(len(targets), -1)
    ok = np.isfinite(d)
    col = np.asarray(colors, np.float64)[np.minimum(nn, len(points) - 1)]
    cnt = ok.sum(axis=1)
    out = (col * ok[:, :, None]).sum(axis=1) / np.maximum(cnt, 1)[:, None]
    lonely = cnt == 0
    if lonely.any():
        out[lonely] = np.asarray(colors, np.float64)[tree.query(targets[lonely], k=1)[1]]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _voxel_keys(points: np.ndarray, size: float) -> np.ndarray:
    """(N,) int64: noktanın vokseli tek sayıda; sayıların sırası voksellerin (x, y, z) sırasıdır."""
    cell = np.floor(np.asarray(points, np.float64) / size).astype(np.int64)
    cell -= cell.min(axis=0)
    span = cell.max(axis=0) + 1
    return (cell[:, 0] * span[1] + cell[:, 1]) * span[2] + cell[:, 2]


def voxel_means(points: np.ndarray, colors: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Voksel başına ortalama nokta ve renk (uint8)."""
    if not len(points):
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    _, inv, cnt = np.unique(_voxel_keys(points, size), return_inverse=True, return_counts=True)
    p, c = (
        np.stack([np.bincount(inv, x[:, k], len(cnt)) for k in range(3)], axis=1) / cnt[:, None]
        for x in (points, colors)
    )
    return p, np.clip(np.round(c), 0, 255).astype(np.uint8)


def _neighbor_rows(tree: Any, centers: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """centers'ın radius çevresindeki noktalar (tree: cKDTree), tek dizide: (merkezin satırı, noktanın satırı); merkez
    sırasında."""
    near = tree.query_ball_point(centers, radius)
    counts = np.fromiter(map(len, near), np.int64, len(near))
    rows = np.fromiter(chain.from_iterable(near), np.int64, int(counts.sum()))
    return np.repeat(np.arange(len(near)), counts), rows


def _row_quantile(rows: np.ndarray, x: np.ndarray, n: int, q: float) -> np.ndarray:
    """(n,) satır başına x'in q'uncu yüzdeliği (np.percentile gibi doğrusal ara değer); değeri olmayan satırda NaN.
    rows: x'in satırları, artan sırada."""
    counts = np.bincount(rows, minlength=n)
    x = x[np.lexsort((x, rows))]
    has = counts > 0
    at = (counts[has] - 1) * (q / 100.0)
    low = np.floor(at).astype(np.int64)
    first = np.cumsum(counts)[has] - counts[has]
    a, b = x[first + low], x[first + np.minimum(low + 1, counts[has] - 1)]
    t = at - low
    out = np.full(n, np.nan)
    out[has] = np.where(t < 0.5, a + (b - a) * t, b - (b - a) * (1.0 - t))
    return out


def column_data(
    origins: np.ndarray, normals: np.ndarray, centers: np.ndarray, points: np.ndarray, colors: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertex başına (origins, normals) normal çevresindeki COLUMN_RADIUS_M silindirde saç noktalarının yüksekliği
    (COLUMN_PERCENTILE yüzdeliği; yoksa NaN), o yüksekliğin COLUMN_COLOR_BAND_M içindeki noktaların (yoksa en
    yakınlarının) ortalama rengi ve geçerlilik. centers: adayların arandığı nokta (ışının çarpma noktası)."""
    from scipy.spatial import cKDTree

    if not len(points) or not len(origins):
        return np.full(len(origins), np.nan), np.zeros((len(origins), 3)), np.zeros(len(origins), bool)
    pts, cols = np.asarray(points, np.float64), np.asarray(colors, np.float64)
    tree = cKDTree(pts)

    def block(at: np.ndarray) -> np.ndarray:
        """(len(at), 4): yükseklik ve renk."""
        n = len(at)
        row, cand = _neighbor_rows(tree, centers[at], COLUMN_QUERY_M)
        d = pts[cand] - origins[at][row]
        h = np.einsum("ij,ij->i", d, normals[at][row])
        sel = np.einsum("ij,ij->i", d, d) - h * h < COLUMN_RADIUS_M**2
        sel &= (h > -REACH_IN_M) & (h < REACH_OUT_M)
        sel &= np.bincount(row[sel], minlength=n)[row] >= COLUMN_MIN_POINTS
        row, cand, h = row[sel], cand[sel], h[sel]
        height = _row_quantile(row, h, n, COLUMN_PERCENTILE)
        # İki katmanlı sütunda (noktaların bir kısmı alçakta, öbürü yüksekte) yükseklik aradaki boşluğa düşebilir ve
        # bant boş kalır: o zaman en yakın noktalar. NaN renk dolguyla görülmeyen saçın hepsini karartıyordu (Set A).
        off = np.abs(h - height[row])
        nearest = np.full(n, np.inf)
        np.minimum.at(nearest, row, off)
        band = off <= np.maximum(COLUMN_COLOR_BAND_M, nearest)[row]
        row, picked = row[band], cols[cand[band]]
        count = np.maximum(np.bincount(row, minlength=n), 1)
        color = [np.bincount(row, picked[:, k], n) / count for k in range(3)]
        return np.stack([height, *color], axis=1)

    out = rowwise(block, np.arange(len(origins)), block=NEIGHBOR_BLOCK)
    return out[:, 0], out[:, 1:], np.isfinite(out[:, 0])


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
    d, nn = cKDTree(hp).query(v, k=min(CONF_KNN, len(hp)), distance_upper_bound=CONF_RADIUS_M, workers=-1)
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
    """(M,) saçsız oylu ve rengi (a*, b*) deriye yakın tarama noktalarının satırları (SKIN_VOXEL_M vokselinde bir nokta).
    Deri rengi saçsız noktaların medyanı; silüet kenarının renksiz açık noktaları deri sayılmaz."""
    with np.errstate(invalid="ignore"):
        rows = np.flatnonzero(np.isfinite(hair_vote) & (hair_vote < HAIR_VOTE_MIN))
    if not len(rows):
        return rows
    ab = _lab(np.asarray(colors)[rows])[:, 1:]
    ref = np.median(ab, axis=0)
    limit = max(SKIN_AB_FLOOR, SKIN_AB_RATIO * float(np.linalg.norm(ref)))
    rows = rows[np.linalg.norm(ab - ref, axis=1) < limit]
    if not len(rows):
        return rows
    return rows[np.sort(np.unique(_voxel_keys(np.asarray(points)[rows], SKIN_VOXEL_M), return_index=True)[1])]


def _hair_shell(
    poisson_path: Path,
    to_canonical: Callable[[np.ndarray], np.ndarray],
    points: np.ndarray,
    votes: np.ndarray,
    eye_centers: np.ndarray,
    head_center: np.ndarray,
    target_faces: int,
    simplify: Callable[[np.ndarray, np.ndarray, int], tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Poisson yüzeyinin saç bölgesi, sadeleştirilmiş: vertex'ler, dışa bakan üçgenler, vertex'lerin taramanın bittiği
    kenara uzaklığı ve rapor. points, votes: oy almış tarama noktaları ve saç oyları; simplify: simplify.Simplifier."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    mesh = o3d.io.read_triangle_mesh(str(poisson_path))
    if len(mesh.triangles) == 0:
        raise RuntimeError(f"Poisson yüzeyi boş ya da okunamadı: {poisson_path}")
    V = np.asarray(to_canonical(np.asarray(mesh.vertices, np.float64)), np.float64)
    T = np.asarray(mesh.triangles, np.int64)
    d, nn = cKDTree(points).query(V, k=VOTE_KNN, distance_upper_bound=VOTE_RADIUS_M, workers=-1)
    ok = np.isfinite(d)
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
    if len(hf) > target_faces:
        hv, hf = simplify(hv, hf, target_faces)
    simple = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(hv), o3d.utility.Vector3iVector(hf))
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
    # taramanın bittiği kenar: Poisson'un budanmış sınırı (saç etiketinin sınırı değil: saç çizgisi ve renk deliği
    # yüzeyin ortasıdır)
    edge = V[_boundary_vertices(T)]
    edge_d = cKDTree(edge).query(sv, k=1, workers=-1)[0] if len(edge) else np.full(len(sv), np.inf)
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
    }
    return sv, sf, edge_d, info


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
    normals: np.ndarray | None = None,
    fit_ears: Callable[[np.ndarray, np.ndarray | None], list[EarFit]] | None = None,
) -> HairSurface:
    """Poisson yüzeyinin saç bölgesi, kanonik çerçevede. points: tarama noktaları (kanonik), hair_vote: (N,) saç oyu
    (NaN = oysuz), colors: (N, 3) uint8; eye_centers (E, 3) kaş bölgesi, head_center üçgen yönü denetimi için
    (oturtmadan, kanonik); camera_centers (C, 3) güvenin bakış açısı için (kanonik; yoksa bakılmaz); normals: (N, 3)
    noktaların normali (kanonik; yoksa deri kanıtı normalsizdir). fit_ears: (deri noktaları, normalleri) → kulaklar;
    yüzey ayrı süreçte sadeleşirken (~3 sn) koşar, sonucu HairSurface.ears'tadır."""
    from app.pipeline.scan.simplify import Simplifier

    t0 = time.perf_counter()
    points = np.asarray(points, np.float64)
    voted = np.isfinite(hair_vote)
    if not voted.any():
        raise RuntimeError("tarama noktalarında saç oyu yok")
    simplify = Simplifier()
    with closing(simplify), ThreadPoolExecutor(1) as pool:
        shell = pool.submit(
            _hair_shell,
            poisson_path,
            to_canonical,
            points[voted],
            hair_vote[voted],
            eye_centers,
            head_center,
            target_faces,
            simplify,
        )
        with np.errstate(invalid="ignore"):
            is_hair = voted & (hair_vote >= HAIR_VOTE_MIN)
        hair_pts, hair_col = points[is_hair], np.asarray(colors)[is_hair]
        light = light_outliers(_lab(hair_col)[:, 0])
        keep_pts, keep_col = hair_pts[~light], hair_col[~light]
        vox_pts, vox_col = voxel_means(keep_pts, keep_col, SKIN_VOXEL_M)
        skin = skin_evidence(points, hair_vote, colors)
        skin_n = None if normals is None else np.asarray(normals, np.float64)[skin]
        ears = None if fit_ears is None else fit_ears(points[skin], skin_n)
        sv, sf, edge_d, info = shell.result()
        painted = pool.submit(point_colors, sv, keep_pts, keep_col)
        conf = surface_confidence(sv, sf, hair_pts, camera_centers, edge_d)
        col = painted.result()
    info |= {
        "light_points_dropped": round(float(light.mean()), 4) if len(light) else 0.0,
        "hair_points": len(vox_pts),
        "confidence": [round(float(x), 3) for x in np.percentile(conf, [10, 50, 90])],
        "skin_points": len(skin),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    return HairSurface(sv, sf, col, info, conf, vox_pts, vox_col, points[skin], skin_n, ears)


# ---------------------------------------------------------------- başın arkası ve kulaklar


def tuck_scalp(
    surface: HairSurface, flame_vertices: np.ndarray, flame_faces: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Arkada gözlenen saçın içinde kaldığı kafa derisini saçın altına indirir, kulakları taramadaki yerine ve biçimine
    getirir. Dönen: (V, 3) vertex'lere eklenecek kayma (metre) ve rapor.

    En küçük kareler: min Σ w (n·u − hedef)² + bükülme · |u − komşuların doğrusal tahmini|². Bükülme TUCK_SMOOTHING'dir,
    pürüz kalırsa katları. Hedef, kafa derisinin gözlenen saçın TUCK_CLEARANCE_M altında olmasıdır (zaten altındaysa 0);
    ağırlığı saçın güveni. Kepçenin kayması bilinir (ears.fit_ears), kökü oturan yerine TUCK_ROOT_WEIGHTS ile bağlıdır,
    çevredeki deri ona yumuşakça uyar; kulak taramaya oturmadıysa tek parça, biçimi bozulmadan komşu deriyi izler. Yüz,
    göz bölgesi, başın ön yarısı ve boynun altı tam 0 kayar. Derinin kayması TUCK_MAX_M'yi aşarsa ValueError."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    from app.eval.likeness import REGIONS, flame_region_labels
    from app.pipeline.fitting.eyelids import EYEBALL_FIRST_VERTEX
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.scan.ears import _face_normals, fit_ears

    data = load_flame_data()
    tmpl = data.v_template.astype(np.float64)
    fv = np.asarray(flame_vertices, np.float64)
    head_f = np.asarray(flame_faces, np.int64)
    head_f = head_f[(head_f < EYEBALL_FIRST_VERTEX).all(axis=1)]
    nv = len(fv)
    head = np.arange(nv) < EYEBALL_FIRST_VERTEX
    ear_fits = surface.ears
    if ear_fits is None:
        ear_fits = fit_ears(fv, head_f, surface.skin_points, surface.skin_normals)
    pinna = _pinna(tmpl, head_f)
    ears = np.zeros(nv, bool)
    known, goal = np.zeros((nv, 3)), np.zeros((nv, 3))  # oturan kulağın kayması: kepçe (sabit) ve kök (hedef)
    root = np.zeros(nv, bool)
    for fit in ear_fits:
        ears[fit.ids] = True
        if fit.move is not None:
            inner = pinna[fit.ids]
            known[fit.ids[inner]] = fit.move[inner]
            goal[fit.ids[~inner]] = fit.move[~inner]
            root[fit.ids[~inner]] = True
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
    offset = known.copy()
    smoothing, root_weight = TUCK_SMOOTHING, TUCK_ROOT_WEIGHTS[0]
    if target.any() or known.any():
        conf = np.ones(len(surface.vertices)) if surface.confidence is None else surface.confidence
        obs_f = np.asarray(surface.faces, np.int64)
        weight = np.zeros(nv)
        weight[rows] = np.einsum("ij,ij->i", hits.bary[rows], np.asarray(conf)[obs_f[hits.tri[rows]]])
        free = (skin & (az > TUCK_FREE_AZ_DEG) & (el > TUCK_FREE_MIN_EL_DEG)) | root

        # Değişkenler: serbest vertex başına bir kayma, oturmayan kulak başına bir öteleme. Oturan kepçeninki bilinir;
        # öbür vertex'lerin satırı boş: 0 kayar.
        mover = np.full(nv, -1)
        mover[free] = np.arange(int(free.sum()))
        n_free = int(free.sum())
        for fit in ear_fits:
            if fit.move is None:
                mover[fit.ids] = n_free
                n_free += 1
        moving = np.flatnonzero(mover >= 0)
        expand = sp.coo_matrix((np.ones(len(moving)), (moving, mover[moving])), shape=(nv, n_free)).tocsr()
        rough = linear_deviation(fv, head_f)
        bend = rough @ expand
        along = sp.hstack([sp.diags(normals[:, k]) @ expand for k in range(3)]).tocsr()  # n·u
        data_lhs = along.T @ sp.diags(weight) @ along
        data_rhs = along.T @ (weight * target)
        pull = np.concatenate([bend.T @ (rough @ known[:, k]) for k in range(3)])
        rooted = expand.T @ sp.diags(root.astype(np.float64)) @ expand
        neck = np.clip((el - TUCK_NECK_EL_DEG[0]) / (TUCK_NECK_EL_DEG[1] - TUCK_NECK_EL_DEG[0]), 0.0, 1.0)
        hold = 1e-5 * sp.identity(n_free)  # verisiz yer çok zayıf 0'a
        hold = hold + expand.T @ sp.diags(TUCK_NECK_HOLD * neck * (free & ~ears)) @ expand
        root_rhs = np.concatenate([expand.T @ goal[:, k] for k in range(3)])
        # pürüz, kulağın kökünden uzakta ölçülür: oradaki bükülme kulağın kendi kaymasıdır, katılıkla azalmaz
        smooth = free & ~ears & ~(_adjacency(head_f, nv) @ ears.astype(np.float64) > 0)
        seam = head_f[ears[head_f].any(axis=1) & ~pinna[head_f].all(axis=1)]  # kök ve kulağa değen deri
        for root_weight in TUCK_ROOT_WEIGHTS:
            for smoothing in TUCK_SMOOTHING * 2.0 ** np.arange(TUCK_SMOOTHING_ROUNDS):
                stiff = smoothing * (bend.T @ bend) + hold + root_weight * rooted
                u = spla.spsolve(
                    (data_lhs + sp.block_diag([stiff] * 3)).tocsc(),
                    data_rhs + root_weight * root_rhs - smoothing * pull,
                ).reshape(3, -1)
                offset = known + np.stack([expand @ u[k] for k in range(3)], axis=1)
                if np.linalg.norm(rough @ offset, axis=1)[smooth].max() <= TUCK_MAX_ROUGH_M:
                    break
            if (np.einsum("ij,ij->i", _face_normals(fv, seam), _face_normals(fv + offset, seam)) > 0).all():
                break
    size = np.linalg.norm(offset, axis=1)
    if not size[~ears].max() <= TUCK_MAX_M:  # NaN da buraya düşer
        raise ValueError(f"arka kafa derisi kayması akla yatkın değil: en çok {size[~ears].max() * 1000:.1f} mm")
    info = {
        "tuck_max_mm": round(float(size[~ears].max()) * 1000.0, 1),
        "tuck_vertices": int((size > 5e-5).sum()),
        "tuck_smoothing": float(smoothing),
        "ear_root_weight": float(root_weight),
        "ear_shift_mm": [round(float(size[fit.ids].max()) * 1000.0, 1) for fit in ear_fits],
        "ear_from_scan": [fit.move is not None for fit in ear_fits],
        "ears": [fit.info for fit in ear_fits],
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
    hair_probability: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> HairMesh:
    """Gözlenen saç yüzeyi + oturtmanın kafası → kafa derisinin üstünde düzgün, kenarı saydamlaşan saç katmanı
    (HairMesh). hair_probability: (noktalar, normaller) → [0, 1] saç olasılığı, görülmeyende NaN (views.hair_probability);
    yoksa ya da hata verirse saç çizgisi yalnız gözlenen yüzeyden. Hepsi kanonik çerçeve, metre."""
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

    # 2. Kafa derisi bölgesi: gözlenen saçın altındaki ya da dolguya açık FLAME vertex'leri ve çevrelerinde CAP_RINGS
    #    halka (saç çizgisinin dışındaki şerit yüze taşar); göz ve kulak kepçesi hariç. Loop ile inceltilir.
    obs_scene = _scene(obs_v, obs_f)
    flame_hits = hair_under(fv, _vertex_normals(fv, head_f), obs_scene, REACH_OUT_M, REACH_IN_M)
    seed = head & (
        (flame_hits.has & (hard_obs < 0.5) & ~pinna)
        | ((hard_fill < 0.5) & (fv[:, 1] >= nape_y - SHELL_FRONT_MARGIN_M))
    )
    ring = _adjacency(head_f, nv)
    for _ in range(CAP_RINGS):
        seed |= (ring @ seed.astype(np.float64) > 0) & head & ~eyes
    region_f = head_f[seed[head_f].all(axis=1) & ~pinna[head_f].any(axis=1)]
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

    fill_ok = (
        (at_flame(hard_fill) < 0.5)
        & (bv[:, 1] >= nape_y)
        & ((bv[:, 2] <= ear_z + SHELL_FRONT_MARGIN_M) | (bv[:, 1] >= brow_y))
    )

    # 3. Üyelik (gözlenen saçın altı + deri kanıtı olmayan görülmeyen kafa derisi), saç çizgisi ve katman.
    hits = hair_under(bv, bn, obs_scene, REACH_OUT_M, REACH_IN_M)
    observed = hits.has & (at_flame(hard_obs) < 0.5)
    skin = (
        cKDTree(skin_pts).query(bv, k=1, distance_upper_bound=SKIN_SUPPORT_M)[0] < SKIN_SUPPORT_M
        if len(skin_pts)
        else np.zeros(len(bv), bool)
    )
    member = observed | (fill_ok & ~skin)
    member_f = _keep_large_pieces(bv, bf[member[bf].all(axis=1)])
    if not len(member_f):
        raise RuntimeError("saç katmanı boş")
    member = np.zeros(len(bv), bool)
    member[member_f] = True
    probability = _edge_probability(bv, bf, bn, member, np.where(hits.has, -hits.s, 0.0), hair_probability)
    line_d = _signed_line_distance(bv, bf, probability, 10.0 * EDGE_BAND_M)
    cap_f = _keep_large_pieces(bv, bf[(line_d < EDGE_BAND_M)[bf].all(axis=1)])
    if not len(cap_f):
        raise RuntimeError("saç katmanı boş")
    base_v, cap_f, used = _compact(bv, cap_f)
    gap = _skin_gap(bv, bf, bn, line_d, surface)[used]
    cap_n, line_d = bn[used], line_d[used]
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

    thick_data = np.maximum(thick_data - gap, 0.0)  # taramanın derisinden

    # 4. Kalınlık zarı. Taranmamış kenar (ense, dolgunun ucu) SHELL_EDGE_THICKNESS_M'ye çekilir; verili saç çizgisi
    #    verinin kalınlığını sürdürür. Çizginin dışında katman kafa derisine iner (EDGE_RAMP_M).
    far = _surface_distance(base_v, cap_f, rows, EDGE_BAND_M) >= EDGE_BAND_M
    rim = far & (line_d > -EDGE_RIM_M)
    w_total = weight + EDGE_WEIGHT * rim
    target = weight * thick_data + EDGE_WEIGHT * SHELL_EDGE_THICKNESS_M * rim
    fallback = float(np.median(thick_data[has])) if has.any() else 0.005
    thick = smooth_thickness(
        cap_f,
        nc,
        w_total,
        np.where(w_total > 0, target / np.maximum(w_total, 1e-12), 0.0),
        SMOOTHING * 4.0 ** (CAP_SUBDIVISIONS - 2),
        fallback,
    )
    margin = _edge_margin(line_d)
    start, end = EDGE_RAMP_M
    ramp = 1.0 - _smoothstep((line_d - start) / (end - start))
    thick = margin + np.maximum(thick - margin, 0.0) * ramp
    hair_v = base_v + thick[:, None] * cap_n
    rim_d = _surface_distance(base_v, cap_f, _boundary_vertices(cap_f), EDGE_FADE_M)

    # 5. Vertex rengi (dokusuz yedek): verisi olmayan yer harmonik dolar.
    fallback_c = np.median(values[known], axis=0) if known.any() else np.full(3, 60.0)
    col = harmonic_fill(cap_f, known, values, ~known, fallback_c)

    # 6. Son denetim: kafa derisinin margin'den yakınına inen vertex (Loop yüzeyi FLAME'in içbükey yerinde dışında
    #    kalabilir) itilir; itme sallanırsa ona değen üçgen atılır.
    hair_v, push = push_out(hair_v, fv, head_f, margin)
    hair_v, cap_f2, kept = _drop_inside(hair_v, cap_f, fv, head_f)

    # 7. Saydamlık; değiştiği yerde üçgenler küçülür (3,5 mm'lik üçgende geçiş testere dişi gibi görünür). Bölünen
    #    kenarın ortası içbükey yerde kafa derisine yaklaşır: o da itilir.
    out = np.concatenate([hair_v, col[kept], line_d[kept, None], rim_d[kept, None]], axis=1)
    alpha = _edge_alpha(out[:, 6], out[:, 7])
    for _ in range(EDGE_SPLITS):
        cap_f2, parents = _split_fading_edges(cap_f2, alpha)
        out = np.concatenate([out, out[parents].mean(axis=1)])
        alpha = _edge_alpha(out[:, 6], out[:, 7])
    out[:, :3], _ = push_out(out[:, :3], fv, head_f, _edge_margin(out[:, 6]))
    final_sd = signed_distance(out[:, :3], fv, head_f)
    confident = has & (weight > 0.3)
    on_line = np.abs(line_d) < 0.5 * EDGE_RIM_M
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
        "thickness_mm": [
            round(float(x) * 1000.0, 1) for x in np.percentile(thick[line_d < 0], [10, 50, 90])
        ],
        "skin_gap_mm": [round(float(x) * 1000.0, 1) for x in np.percentile(gap[line_d > 0], [10, 50, 90])]
        if (line_d > 0).any()
        else [],
        "line_thickness_mm": round(float(np.median(thick[on_line])) * 1000.0, 1) if on_line.any() else None,
        "band_share": round(float((line_d > 0).mean()), 4),
        "color_filled_share": round(float(1.0 - known.mean()), 4),
        "nape_y_mm": round(nape_y * 1000.0, 1),
        "nape_source": nape_source,
        "pushed_vertices": int((push > 0).sum()),
        "dropped_inside_vertices": int(nc - len(kept)),
        "inside_share": round(float(np.mean(final_sd < 0.0)), 4),
        "min_clearance_mm": round(float(final_sd.min()) * 1000.0, 2),
        "vertices": len(out),
        "faces": len(cap_f2),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    return HairMesh(
        vertices=out[:, :3].astype(np.float32),
        faces=cap_f2,
        colors=np.clip(np.round(out[:, 3:6]), 0, 255).astype(np.uint8),
        info=info,
        alpha=alpha.astype(np.float32),
        line_distance=out[:, 6],
    )


def _skin_height(
    origins: np.ndarray, normals: np.ndarray, points: np.ndarray | None, point_normals: np.ndarray | None
) -> np.ndarray:
    """(N,) metre: normal boyunca taramanın derisi (SKIN_COLUMN_M silindirinde, normali uyan noktaların medyanı); yeterli
    nokta yoksa NaN."""
    from scipy.spatial import cKDTree

    if points is None or point_normals is None or not len(points) or not len(origins):
        return np.full(len(origins), np.nan)
    pts, pn = np.asarray(points, np.float64), np.asarray(point_normals, np.float64)
    tree = cKDTree(pts)

    def block(at: np.ndarray) -> np.ndarray:
        row, near = _neighbor_rows(tree, origins[at], float(np.hypot(SKIN_REACH_M, SKIN_COLUMN_M)))
        d = pts[near] - origins[at][row]
        h = np.einsum("ij,ij->i", d, normals[at][row])
        ok = (np.einsum("ij,ij->i", d, d) - h * h < SKIN_COLUMN_M**2) & (np.abs(h) < SKIN_REACH_M)
        ok &= np.einsum("ij,ij->i", pn[near], normals[at][row]) > SKIN_MIN_COS
        ok &= np.bincount(row[ok], minlength=len(at))[row] >= SKIN_MIN_POINTS
        return _row_quantile(row[ok], h[ok], len(at), 50.0)

    return rowwise(block, np.arange(len(origins)), block=NEIGHBOR_BLOCK)


def _skin_gap(
    v: np.ndarray, f: np.ndarray, normals: np.ndarray, line_d: np.ndarray, surface: HairSurface
) -> np.ndarray:
    """(N,) metre: taramanın derisi modelin derisinden ne kadar dışarıda (+). Saç çizgisinin dışında ölçülür, saçın
    altında SKIN_GAP_FADE_M'de 0'a söner."""
    height = np.full(len(v), np.nan)
    rows = np.flatnonzero(line_d > 0.5 * EDGE_RIM_M)
    height[rows] = _skin_height(v[rows], normals[rows], surface.skin_points, surface.skin_normals)
    seen = np.isfinite(height)
    if not seen.any():
        return np.zeros(len(v))
    weight = np.where(seen, 1.0, 0.5 * (SKIN_GAP_SMOOTH_M / SKIN_GAP_FADE_M) ** 2)
    return _smooth_on_surface(v, f, np.where(seen, height, 0.0), SKIN_GAP_SMOOTH_M, weight)


def _edge_margin(line_d: np.ndarray) -> np.ndarray:
    """(N,) katmanın kafa derisinden en az yüksekliği: içeride SCALP_MARGIN_M, saç çizgisinde ve dışında EDGE_MARGIN_M."""
    return EDGE_MARGIN_M + (SCALP_MARGIN_M - EDGE_MARGIN_M) * _smoothstep(-line_d / EDGE_BAND_M)


def _edge_alpha(line_d: np.ndarray, rim_d: np.ndarray) -> np.ndarray:
    """(N,) opaklık: saç çizgisinin dışına EDGE_FADE_M'de, açık sınıra EDGE_RIM_M'de 0'a iner."""
    return np.minimum(1.0 - _smoothstep(line_d / EDGE_FADE_M), _smoothstep(rim_d / EDGE_RIM_M))


def _split_fading_edges(f: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Saydamlığın değiştiği (iki ucu birden 0 ya da 1 olmayan) kenarları ortadan böler, komşu üçgenler de uyar: açık
    kenar kalmaz. Dönen: üçgenler ve yeni vertex'lerin iki ucu (K, 2); yeni vertex'ler eskilerin arkasına eklenir."""
    f = np.asarray(f, np.int64)
    n = len(alpha)
    e = _edges(f)
    split = (alpha[e].min(axis=1) < 1.0) & (alpha[e].max(axis=1) > 0.0)
    middle = np.full(len(e), -1)
    middle[split] = n + np.arange(int(split.sum()))
    ends = np.sort(np.stack([f, np.roll(f, -1, axis=1)], axis=2), axis=2)  # (F, 3 kenar, 2)
    mid = middle[np.searchsorted(e[:, 0] * n + e[:, 1], ends[..., 0] * n + ends[..., 1])]
    count = (mid >= 0).sum(axis=1)
    # bir ya da iki bölünen kenarda üçgen döndürülür: bölünmeyen kenar(lar) sonda
    turn = np.where(count == 1, np.argmax(mid >= 0, axis=1), 0)
    turn = np.where(count == 2, (np.argmax(mid < 0, axis=1) + 1) % 3, turn)
    order = (np.arange(3) + turn[:, None]) % 3
    a, b, c = np.take_along_axis(f, order, axis=1).T
    ab, bc, ca = np.take_along_axis(mid, order, axis=1).T
    parts = [f[count == 0]]
    for k, tris in (
        (1, ((a, ab, c), (ab, b, c))),
        (2, ((a, ab, bc), (ab, b, bc), (a, bc, c))),
        (3, ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))),
    ):
        sel = count == k
        parts += [np.stack([x[sel] for x in tri], axis=1) for tri in tris]
    return np.concatenate(parts), e[split]


def _edge_probability(
    v: np.ndarray,
    f: np.ndarray,
    normals: np.ndarray,
    member: np.ndarray,
    height: np.ndarray,
    hair_probability: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
) -> np.ndarray:
    """(N,) saç olasılığı: üyelik sınırının EDGE_MASK_M çevresinde karelerin maskesinden, gerisinde (ve hiçbir karenin
    görmediği yerde) üyelikten 1 ya da 0; yüzeyde EDGE_SMOOTH_M yumuşatılmış. height: gözlenen saçın yüksekliği."""
    out = member.astype(np.float64)
    if hair_probability is not None and member.any() and not member.all():
        near = _surface_distance(v, f, np.flatnonzero(member), EDGE_MASK_M) < EDGE_MASK_M
        near &= _surface_distance(v, f, np.flatnonzero(~member), EDGE_MASK_M) < EDGE_MASK_M
        rows = np.flatnonzero(near)
        try:
            lift = np.maximum(height[rows], SCALP_MARGIN_M)
            p = np.asarray(hair_probability(v[rows] + lift[:, None] * normals[rows], normals[rows]), np.float64)
            seen = np.isfinite(p)
            out[rows[seen]] = p[seen]
        except Exception:
            log.exception("saç çizgisi maskelerden okunamadı; gözlenen yüzeyin sınırı kullanılıyor")
    return _smooth_on_surface(v, f, out, EDGE_SMOOTH_M)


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
    from app.pipeline.scan.ears import fit_ears
    from app.pipeline.scan.points import load_scan_points
    from app.pipeline.scan.views import hair_probability, scan_views
    from app.pipeline.texture.projection import Visibility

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
    head_f = f[(f < EYEBALL_FIRST_VERTEX).all(axis=1)]
    surface = observed_hair(
        work / "dense" / POISSON_FILE,
        al.apply,
        al.apply(scan.points),
        scan.hair,
        scan.colors,
        eye_centers=np.stack([joints[EYE_JOINT[eye]] for eye in EYES]),
        head_center=v[:EYEBALL_FIRST_VERTEX].mean(axis=0),
        camera_centers=al.apply(np.stack([-c.R.T @ c.t for c in cams])),
        normals=None if scan.normals is None else scan.normals @ al.R.T,
        fit_ears=lambda p, n: fit_ears(v, head_f, p, n),
    )
    offset, tuck = tuck_scalp(surface, v, f)
    views = scan_views(cams, al)
    head = Visibility(v + offset, f)
    hair = build_hair(surface, v + offset, f, lambda p, n: hair_probability(work, views, p, n, head))
    hair.head_offset = offset
    hair.scan = (work, views)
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
