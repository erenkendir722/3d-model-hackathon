"""FLAME'i taramaya kaydetme (Faz 2.7). Sahip: Eren.

Başlangıç Yol 1 oturtmasıdır (kapaklar ve göz bölgesi kaydırması dahil). Çıktı yine FLAME topolojisidir (5023
vertex): bölgeler, ölçüm noktaları ve araçlar değişmeden çalışır.

Tarama, yüz noktalarının Procrustes'iyle (align.py) oturtmanın kanonik çerçevesine taşınır ve kayıt boyunca bu
duruşta kalır. Yol 1 kameraları (doku) aynı gömme noktalarıyla kurulduğu için taramanın duruşu da yüz
noktalarınınki olmalı: Set A'da yüzeyi en iyi örten katı düzeltme 2,3° (çoğu pitch) ama yüz noktası artığını
2,34 → 2,86 mm büyütüyor. Kalan fark (alın +2, çene −1,5 mm) şekle geçer. Katı düzeltme isteğe bağlı
(RegistrationParams.rigid).

Kademeli serbestlik (plan 2.7, 2.7b):
  A. Şekil: FLAME'in 300 şekil bileşeni, Yol 1'in β'sından. Kapalı biçimde IRLS (her turda eşleşme yenilenir).
  A2. Dudak (2.7b): şekil sabit; yalnız alt yüzde FLAME'in ifade bileşenleri (lower_face_mask), dudak noktaları ön
     fotoğrafın yüz noktasında. Ön fotoğrafın PnP kamerası yoksa aşama yok, dudak noktaları Yol 1'de kalır.
     Ayrıntı: lip_stage.
  B. Ofset: vertex başına yer değiştirme; seyrek doğrusal sistem, yine IRLS.
Kayıplar:
  - Taramadan FLAME'e ve FLAME'den taramaya düzleme uzaklık, Huber. Yalnız saçsız noktalar (kare başına saç
    ve kaş maskesi oylaması, vertex çevresinde saç payı); yüz, kulak ve boyun; yalnız tarama kameralarının
    gördüğü yüzey. İki yönün ağırlığı kapsanan vertex başına 1: FLAME'in sık olduğu burun ile seyrek olduğu alın
    aynı ölçekte.
  - Yüz noktaları (gömme, kontur hariç; çene ucu dahil) Yol 1'deki yerlerinde, derinlikleri taramadan: gözler ve
    çene ucu ön fotoğrafın görüntüsünde (kamera ışını boyunca serbest), burun ve dudak Yol 1 yüzeyinin teğet
    düzleminde (normal boyunca serbest). A2 ve B'de dudak noktaları ön fotoğrafın yüz noktasında. Ayrıntı:
    prepare_registration, lip_stage.
  - Şekil öncülü β ~ N(0, 1); Laplace (aşama A'nın yüzeyine göre, düzgün ofset); ofsette teğet bileşene direnç
    (yüzey normali boyunca serbest: doku yüzeyde kaymasın); burunda yumuşak simetri (compute_mirror_map).
  - Taramanın zayıf olduğu yerde (en yakın saçsız nokta uzak: tepe ve saç altı, boynun altı, çene altı) Yol 1'e
    (aşama A'da oturtmaya, B'de aşama A'nın şekline) çekim.
  - Göz bölgesi (göz küresi ve kapaklar) göz başına bütün olarak taşınır: açıklık ve kapak çizgisi kapak
    oturtmasındaki gibi kalır (Faz 1.1, 1.8). Kirpikler taramayı bozar; kapaklar veri terimine girmez.
  - Kulak bölgesi kulak başına benzerlik dönüşümüyle (aşama B); şekil aşamasına kulak verisi girmez.
  - Saç altında (Faz 2.8) FLAME, taramanın saç yüzeyinin (hair.observed_hair) en az scalp_margin_mm içinde: tek
    yönlü terim, veri almayan vertex'lerde; çoğu aşama A'da (RegistrationParams.scalp_shape). Kayıt saç bölgesine
    veri vermediği için orada FLAME Yol 1'e yaslanıyordu: Set A'da kafa arkasında saç Yol 1'in 3–16 mm içinde (kafa
    önden arkaya FLAME öncülünden kısa).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from app.pipeline.scan.dense import ScanCamera

log = logging.getLogger(__name__)

HAIR_VOTE_MAX = 0.5  # nokta, göründüğü karelerin en az yarısında saç maskesindeyse saç sayılır, kayda girmez
# Saç bölgesi: vertex çevresindeki (yarıçap) tarama noktalarının bu payı saçsa veri almaz (arada yumuşak). Saçın
# içinde saç sayılmamış tek tük nokta (bölütleme kaçağı) kafa arkasını ve tepeyi saç yüzeyine çekiyordu.
HAIR_REGION_RADIUS_M = 0.005
HAIR_REGION_SHARE = (0.3, 0.6)
SCAN_VOXEL_M = 0.001  # saçsız noktalar 1 mm vokselde ortalanır (gürültü ~0,3 mm; FLAME kenarı 1,5–4 mm)
STAGE_A_POINTS = 30000  # şekil aşamasında saçsız noktalardan sabit tohumlu alt örnek
# Yüz noktası Procrustes artığı (medyan) bundan büyükse tarama bu oturtmaya ait sayılmaz (başka kişi ya da bozuk
# tarama): kayıt yapılmaz. Set A'da 2,09 mm (MediaPipe'ın üçgenlenmiş noktaları yüzeyden ~2 mm sapıyor).
SCAN_ALIGN_MAX_RESIDUAL_MM = 4.0
LANDMARKS_FILE = "landmarks3d.npz"  # iş klasöründe üçgenlenmiş yüz noktaları önbelleği (align.ScanLandmarks)
# Veri terimi yalnız tarama kameralarının gördüğü yüzeyde: Yol 1 vertex'i 0 kamerada 0, ≥ 3'te tam. Kulak
# arkası, ağız içi, burun deliği görülmez; oradaki eşleşme (kulakla baş arasını dolduran yüzey) FLAME'i katlar.
VISIBLE_CAMERAS = 3
VISIBILITY_TOL_M = 0.001  # ışın vertex'ten bu kadar önce çarparsa örtülü
# Göz bölgesi (FLAME şablonunda, kapak maskesinin elipsi: eyelids.MASK_SEMI_AXES_M): oran ≤ 0,8 içinde tam, 1,1'de
# sıfır. Kapak açıklığı oranı ~0,4 (dikey) ile ~0,75 (köşeler) arasında; kaş ~1,1–1,3'te dışarıda kalır.
EYE_ZONE_RATIO = (0.8, 1.1)
EYE_ZONE_BACK_M = (-0.012, -0.006)  # göz merkezinin bu kadar gerisinde sıfır → tam (şakak dışarıda)
ZONE_ARM_MM = 30.0  # kulak bölgesinin yarıçapı ölçeğinde: ölçek ve dönme öncülünün kolu
# Yüz noktası kısıtının kamerası: ön fotoğrafın Yol 1'in son yüzeyiyle PnP'si. Yol 1'in ön kamerası kapak ve göz
# bölgesi adımlarından önce kestirildi: Set A'da gözler kendi kamerasında 1,90 mm, PnP kamerasında 0,82 mm sapıyor
# (iki kamera 4,7° farklı). Çapalar şekilden bağımsız: burun (taramanın en çok değiştirdiği yer) yalnız kökü ve
# tabanıyla (9, 168, 2) girer; kontur girmez (görünüme göre kayar), çene ucu (152) girer.
FRONT_PNP_NOSE_ANCHORS_MP = (9, 168, 2)
FRONT_PNP_MIN_POINTS = 8
FRONT_PNP_MAX_ROTATION_DEG = 15.0  # Yol 1'in ön kamerasından bundan çok dönerse PnP yanlış çözüm sayılır
# Dudak aşamasının ifade maskesi (FLAME şablonunda, lower_face_mask): subnasale'nin altında tam, subnasale ile iç göz
# köşeleri arasının bu payında sıfır. Göz, kaş ve alın ifadeyle oynamaz.
LIP_MASK_EYE_SHARE = 0.6


@dataclass(frozen=True)
class RegistrationParams:
    """Ağırlıklar kapsanan vertex başına 1 mm² veri terimine görelidir (iki yön birlikte 2)."""

    huber_mm: float = 1.0  # düzleme uzaklıkta Huber eşiği (tarama gürültüsü ~0,3 mm, Set A)
    max_dist_mm: tuple[float, float] = (10.0, 6.0)  # eşleşme sınırı: ilk üç tur, sonrası
    min_normal_cos: float = 0.5  # tarama normali ile FLAME normali arasında en çok 60°
    knn: int = 8  # FLAME'den taramaya: vertex başına yerel düzlem bu kadar noktadan
    shape_iters: int = 15
    offset_iters: int = 15
    shape_prior: float = 1.0  # β² başına
    # Yüz noktasının Yol 1'deki yerinden kısıtlı iki doğrultudaki kayması (mm²) başına (SurfaceTerms.lm_dirs). 5'te
    # Set A'da gözler şekil bileşenlerinin yan etkisiyle 0,6–0,7 mm dışa kaydı; ~5 kat sıkı.
    landmark_shape: float = 25.0  # aşama A
    landmark_offset: float = 25.0  # aşama B
    shape_tangential: float = 0.0  # aşama A: vertex'in Yol 1 yüzeyinde teğet kayması (mm²) başına
    # 3: 10 mm dalga boyunda ayrıntının ~%64'ü kalır, vertex ölçeğindeki pürüz ~1/4'e iner. 1'de Set A'da ölçümün
    # kusur sayacı (eval/defects) 40 sivri çıkıntı buldu (kaş, saç kaçağı, boyun sınırı), 3'te 1; uyum ~0,02 mm
    laplacian: float = 3.0
    tangential: float = 1.0  # ofsetin teğet bileşeni (vertex başına)
    normal_ridge: float = 0.01  # ofsetin normal bileşeni
    anchor_shape: float = 0.1  # kapsamsız vertex'in Yol 1'den ayrılması, aşama A
    anchor_offset: float = 1.0  # kapsamsız vertex'in ofseti, aşama B
    # bölge başına veri ağırlığı çarpanı (_region_names adlarıyla); verilmeyen bölge 1
    region_weights: tuple[tuple[str, float], ...] = ()
    shape_region_weights: tuple[tuple[str, float], ...] = ()  # yalnız aşama A'da, ayrıca
    symmetry: float = 1.0  # burunda ayna vertex çifti başına (değişimin asimetrisi)
    eye_rigid: float = 100.0  # göz bölgesi vertex'inin göz öteleme vektöründen ayrılması, aşama B
    eye_rigid_shape: float = 10.0  # aşama A: göz bölgesi vertex'inin göz küresi ortalamasından ayrı hareketi
    ear_rigid: float = 100.0  # kulak bölgesi vertex'inin kulağın benzerlik hareketinden ayrılması, aşama B
    zone_prior: float = 1.0  # kulak ölçek ve dönmesi: ZONE_ARM_MM kolda mm² başına (veri yoksa yozlaşmasın)
    support_mm: tuple[float, float] = (
        4.0,
        10.0,
    )  # en yakın saçsız tarama noktası: altında kapsanan, üstünde değil
    rigid: bool = False  # taramaya katı düzeltme (aşama A); varsayılan kapalı, yukarıdaki gerekçe
    rigid_prior: float = 1.0  # katı düzeltme öncülü: (100 mm kolda mm)² ve mm² başına
    shape_clamp: float = 3.0  # |β| sınırı (Yol 1 ile aynı)
    # Saç altı (Faz 2.8): saç vertex'inin FLAME'in scalp_margin_mm'den az dışında kalması (mm²), en yakın FLAME
    # vertex'i başına toplam; tek yönlü. Gereken içeri çekme çoğunlukla kafa arkasında (Set A'da saçın 3 mm'den fazla
    # içeride kaldığı yerin %79–100'ü yön ±135–180°): kafa önden arkaya FLAME öncülünden kısa. Bu küresel bir şekil
    # farkı: ağırlık çoğunlukla aşama A'da (şekil bileşenleri), aşama B'de küçük. Set A'da (kusur sayacı, eval/defects):
    #   - yalnız aşama B, 100: 117 sivri (kısıt saç yüzeyinin çukurlarını ve veri/kulak bölgesiyle çatışmayı ofsete
    #     basıyor; Laplace ×30, kısıt yüzeyini düzleştirme, saç altında düzgün RBF alanı, kayıttan sonra ayrı içeri
    #     çekme denendi: 23–105 sivri),
    #   - aşama A 100 (+ B 3): 2 sivri; 50: 1; 30: 0; 20: 0. Aşama A'da kulak Yol 1'e bağlanınca göz çevresi taramadan
    #     0,39 → 0,65–0,94 mm uzaklaştı: bağlanmaz, kulak aşama B'de taramaya oturur (0,71 → 0,64 mm).
    scalp_shape: float = 20.0  # aşama A
    scalp: float = 3.0  # aşama B
    scalp_margin_mm: float = 1.0
    scalp_hysteresis_mm: float = 0.5
    # Dudak aşaması (2.7b, lip_stage): alt yüz maskeli FLAME ifade bileşeni sayısı (0: aşama yok, 2.8'deki gibi).
    lip_expressions: int = 100
    # Işını Yol 1 normaline bundan eğik dudak noktası (köşeler, iç dudak) ışın boyunca Yol 1 derinliğine lip_ray
    # ağırlıkla bağlı (mm² başına): ışın yüzeye teğet, derinliği tarama tek başına vermez.
    lip_oblique_deg: float = 45.0
    lip_ray: float = 5.0
    # Aşama B'de dudak noktalarının ağırlığı (öteki noktalar landmark_offset). Set A'da 25'te dudakta sınırda bir
    # sivri (fark Laplace'ı 1,02 mm, teğet kayma) çıkıyordu; 10'da dudakta en büyük < 0,87 mm, ön fotoğrafa artık
    # 0,38 mm (25'te 0,26).
    lip_offset: float = 10.0


@dataclass
class ScanPoints:
    """Baş maskesiyle süzülmüş yoğun nokta bulutu (COLMAP çerçevesi) ve nokta başına saç oyu."""

    points: np.ndarray  # (N, 3)
    normals: np.ndarray  # (N, 3)
    hair: np.ndarray  # (N,) saç oyu [0, 1]; oy veren kare yoksa NaN
    views: np.ndarray  # (N,) oy veren kare
    colors: np.ndarray | None = None  # (N, 3) uint8 nokta rengi (video karelerinden, COLMAP'in ortalaması)

    def skin(self) -> np.ndarray:
        """(N,) saçsız ve en az iki karede oylanmış."""
        with np.errstate(invalid="ignore"):
            return (self.hair < HAIR_VOTE_MAX) & (self.views >= 2)


@dataclass
class SurfaceTerms:
    """register_surface'in mesh'e bağlı girdileri (şablon tanımları, kanonik çerçeve, metre)."""

    basis: np.ndarray  # (V, 3, K) katsayı başına yer değiştirme (göz bölgesi izdüşümü uygulanmış)
    coef0: np.ndarray  # (K,) başlangıç katsayıları (öncül bunlara göre)
    data_weight: np.ndarray  # (V,) [0, 1] veri terimine giriş
    face_ok: np.ndarray  # (F,) taramanın eşleşebileceği üçgenler
    shape_weight: np.ndarray | None = None  # (V,) aşama A'da data_weight'e ek çarpan
    eye_zones: list[np.ndarray] = field(default_factory=list)  # göz başına (V,) [0, 1]
    eye_balls: list[np.ndarray] = field(default_factory=list)  # göz başına göz küresi vertex'leri
    ear_zones: list[np.ndarray] = field(default_factory=list)  # kulak başına (V,) [0, 1]
    sym_pairs: np.ndarray | None = None  # (P, 2) ayna çiftleri (i, ayna(i)); i burunda
    lm_faces: np.ndarray | None = None  # (L,) gömülü noktaların üçgeni
    lm_bary: np.ndarray | None = None  # (L, 3)
    lm_targets: np.ndarray | None = None  # (L, 3) Yol 1'deki yerleri
    # (L, 2, 3) kaymanın cezalandığı iki doğrultu: ön kameranın görüntü düzlemi (camera_plane_dirs; ışın serbest)
    # ya da Yol 1 yüzeyinin teğet düzlemi (normal serbest). İkinci doğrultu sıfır olabilir: tek doğrultulu kısıt
    # (dudak aşamasında eğik noktanın ışın boyunca derinliği).
    lm_dirs: np.ndarray | None = None
    lm_scale: np.ndarray | None = None  # (L,) nokta başına ağırlık çarpanı (aşamanın ağırlığına); yoksa 1
    # Saç altı (Faz 2.8): gözlenen saç yüzeyi (metre) ve vertex başına [0, 1] ağırlık (veri terimine girmeyen yer)
    hair_vertices: np.ndarray | None = None
    hair_faces: np.ndarray | None = None
    scalp_weight: np.ndarray | None = None


@dataclass
class RegistrationResult:
    vertices: np.ndarray  # (V, 3) float32, metre
    coef: np.ndarray  # (K,) son şekil katsayıları
    offsets: np.ndarray  # (V, 3) aşama B ofsetleri, metre
    rigid_deg: float  # taramaya uygulanan katı düzeltme (kapalıysa 0)
    rigid_mm: float
    report: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- tarama noktaları


def hair_votes(
    points: np.ndarray, offsets: np.ndarray, indices: np.ndarray, cams: list[ScanCamera], hair_dir: Path
) -> tuple[np.ndarray, np.ndarray]:
    """(N,) saç oyu ve oy veren kare sayısı: nokta yalnız onu gören karelerde (stereo_fusion görünürlüğü, CSR)
    oylanır; arkadan bakan kare saçı ön yüze yapıştırmasın. cams görünürlük indeksinin sırasında."""
    import cv2

    from app.pipeline.scan.dense import frame_projection

    counts = np.diff(offsets)
    point_of = np.repeat(np.arange(len(points)), counts)
    hair_n = np.zeros(len(points))
    view_n = np.zeros(len(points))
    for j, cam in enumerate(cams):
        sel = np.flatnonzero(indices == j)
        if not len(sel):
            continue
        mask = cv2.imread(str(Path(hair_dir) / f"{cam.name}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (cam.height, cam.width):
            continue
        px, ok = frame_projection(points[point_of[sel]], cam)
        pts = point_of[sel][ok]
        xi, yi = np.round(px[ok, 0]).astype(np.int64), np.round(px[ok, 1]).astype(np.int64)
        np.add.at(view_n, pts, 1.0)
        np.add.at(hair_n, pts, (mask[yi, xi] > 127).astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        vote = np.where(view_n > 0, hair_n / view_n, np.nan)
    return vote, view_n


def _image_ids(model_txt: Path) -> dict[str, int]:
    ids: dict[str, int] = {}
    for line in (model_txt / "images.txt").read_text(encoding="utf-8").splitlines():
        tok = line.split()
        if len(tok) == 10 and not line.startswith("#") and tok[9].lower().endswith((".jpg", ".jpeg", ".png")):
            ids[tok[9]] = int(tok[0])
    return ids


def load_scan_points(work: Path, cams: list[ScanCamera]) -> ScanPoints:
    """work/dense/head.ply + görünürlük (fused.ply.vis) + saç maskeleri (yoksa yazılır) → ScanPoints."""
    import open3d as o3d

    from app.pipeline.scan.dense import read_visibility
    from app.pipeline.scan.masks import HAIR_MASK_DIR, write_scan_masks

    work = Path(work)
    head = o3d.io.read_point_cloud(str(work / "dense" / "head.ply"))
    pts = np.asarray(head.points, np.float64)
    nrm = np.asarray(head.normals, np.float64)
    if len(pts) == 0 or len(nrm) != len(pts):
        raise RuntimeError("tarama nokta bulutu boş ya da normalsiz")
    index_path = work / "dense" / "head_index.npy"
    if index_path.exists():
        fidx = np.load(index_path)
    else:  # eski taramalar: head.ply, fused.ply'nin satır seçimi (koordinatlar birebir)
        from scipy.spatial import cKDTree

        fused = o3d.io.read_point_cloud(str(work / "dense" / "fused.ply"))
        dist, fidx = cKDTree(np.asarray(fused.points)).query(pts)
        if float(dist.max()) > 1e-9:
            raise RuntimeError("head.ply fused.ply'de bulunamadı")
    offsets, indices = read_visibility(work / "dense" / "fused.ply.vis")
    sub_counts = offsets[fidx + 1] - offsets[fidx]
    sub_offsets = np.zeros(len(fidx) + 1, np.int64)
    np.cumsum(sub_counts, out=sub_offsets[1:])
    take = np.repeat(offsets[fidx] - sub_offsets[:-1], sub_counts) + np.arange(int(sub_offsets[-1]))
    sub_indices = indices[take]
    ids = _image_ids(work / "sparse_txt")
    order = sorted((c for c in cams if c.name in ids), key=lambda c: ids[c.name])
    hair_dir = work / HAIR_MASK_DIR
    missing = [c.name for c in order if not (hair_dir / f"{c.name}.png").exists()]
    if missing:
        write_scan_masks(work, names=missing, hair_only=True)
    vote, views = hair_votes(pts, sub_offsets, sub_indices, order, hair_dir)
    colors = (
        np.clip(np.round(np.asarray(head.colors) * 255.0), 0, 255).astype(np.uint8)
        if head.has_colors() and len(head.colors) == len(pts)
        else None
    )
    return ScanPoints(pts, nrm, vote, views, colors)


def voxel_points(
    points: np.ndarray, normals: np.ndarray, voxel: float = SCAN_VOXEL_M
) -> tuple[np.ndarray, np.ndarray]:
    """Voksel başına ortalama nokta ve birim normal."""
    keys = np.floor(points / voxel).astype(np.int64)
    _, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    p = np.zeros((len(cnt), 3))
    n = np.zeros((len(cnt), 3))
    np.add.at(p, inv, points)
    np.add.at(n, inv, normals)
    p /= cnt[:, None]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return p, n


# ---------------------------------------------------------------- yardımcılar


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _face_normals(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    n = np.cross(b - a, c - a)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)


def _vertex_normals(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    fn = np.cross(b - a, c - a)  # alan ağırlıklı
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)


def _barycentric(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    bary = np.clip(np.stack([1.0 - v - w, v, w], axis=1), 0.0, 1.0)
    return bary / np.maximum(bary.sum(1, keepdims=True), 1e-12)


def _closest_on_mesh(
    v: np.ndarray, faces: np.ndarray, face_ok: np.ndarray, pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) en yakın yüzey noktası ve (N,) üçgen indeksi (yalnız face_ok üçgenleri)."""
    import open3d as o3d

    ok_ids = np.flatnonzero(face_ok)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(v, np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(faces[ok_ids], np.uint32)),
    )
    ans = scene.compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(pts, np.float32)))
    return ans["points"].numpy().astype(np.float64), ok_ids[ans["primitive_ids"].numpy().astype(np.int64)]


def _huber_w(r: np.ndarray, delta: float) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-12))


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def uniform_laplacian(faces: np.ndarray, n_verts: int) -> Any:
    """(V, V) seyrek tekbiçimli Laplace: (L x)_i = x_i − komşu ortalaması."""
    import scipy.sparse as sp

    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    adj = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_verts, n_verts)).tocsr()
    adj.data[:] = 1.0  # çift kenarlar tek sayılır
    deg = np.asarray(adj.sum(axis=1)).reshape(-1)
    inv = sp.diags(1.0 / np.maximum(deg, 1.0))
    return sp.identity(n_verts, format="csr") - inv @ adj


def flipped_faces(before: np.ndarray, after: np.ndarray, faces: np.ndarray) -> int:
    """Normali 90°'den fazla dönen üçgen sayısı."""
    return int((np.einsum("ij,ij->i", _face_normals(before, faces), _face_normals(after, faces)) < 0).sum())


# ---------------------------------------------------------------- çekirdek


@dataclass
class _Rows:
    """Doğrusal artık satırları: r + A @ x (x = 3V vertex yer değiştirmesi), ağırlık w."""

    A: Any  # seyrek (R, 3V)
    r: np.ndarray  # (R,)
    w: np.ndarray  # (R,)
    # katı düzeltme sütunları (R, 6): taramanın ω, τ'suna göre türev (yalnız aşama A, rigid açıkken)
    G: np.ndarray | None = None


def _data_rows(
    v: np.ndarray,
    faces: np.ndarray,
    terms: SurfaceTerms,
    pts: np.ndarray,
    nrm: np.ndarray,
    tree: Any,
    tree_pts: np.ndarray,
    tree_nrm: np.ndarray,
    p: RegistrationParams,
    max_dist: float,
    rigid_center: np.ndarray | None,
) -> tuple[list[_Rows], dict[str, Any]]:
    """İki yönlü düzleme uzaklık satırları (mm), mevcut mesh v'de (mm) doğrusallaştırılmış."""
    import scipy.sparse as sp

    nv = len(v)
    rows: list[_Rows] = []
    # taramadan FLAME'e: nokta ↔ en yakın üçgen, FLAME normali
    q, fid = _closest_on_mesh(v, faces, terms.face_ok, pts)
    tri = faces[fid]
    bary = _barycentric(q, v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
    fn = _face_normals(v, faces)[fid]
    d = pts - q
    dist = np.linalg.norm(d, axis=1)
    dw = (bary * terms.data_weight[tri]).sum(1)
    ok = (dist <= max_dist) & (np.einsum("ij,ij->i", nrm, fn) >= p.min_normal_cos) & (dw > 0)
    idx = np.flatnonzero(ok)
    r1 = np.einsum("ij,ij->i", d[idx], fn[idx])  # + = tarama önde
    nearest_v = tri[idx, np.argmax(bary[idx], axis=1)]
    per_v = np.bincount(nearest_v, minlength=nv).astype(np.float64)
    w1 = dw[idx] / per_v[nearest_v]  # kapsanan vertex başına toplam ~1
    # r = n · (p − q(v + x)) = r1 − Σ_k b_k n · x_{f_k}
    ri = np.repeat(np.arange(len(idx)), 9)
    cols = (3 * tri[idx][:, :, None] + np.arange(3)[None, None, :]).reshape(len(idx), 9)
    vals = -(bary[idx][:, :, None] * fn[idx][:, None, :]).reshape(len(idx), 9)
    A1 = sp.csr_matrix((vals.reshape(-1), (ri, cols.reshape(-1))), shape=(len(idx), 3 * nv))
    G1 = None
    if rigid_center is not None:  # p' = p + ω × (p − c) + τ  →  ∂r/∂ω = (p − c) × n, ∂r/∂τ = n
        G1 = np.concatenate([np.cross(pts[idx] - rigid_center, fn[idx]), fn[idx]], axis=1)
    rows.append(_Rows(A1, r1, w1 * _huber_w(r1, p.huber_mm), G1))
    # FLAME'den taramaya: vertex ↔ en yakın knn noktanın yerel düzlemi
    vn = _vertex_normals(v, faces)
    dk, nn = tree.query(v, k=p.knn)
    c = tree_pts[nn].mean(axis=1)
    m = tree_nrm[nn].sum(axis=1)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    ok2 = (
        (dk[:, 0] <= max_dist) & (np.einsum("ij,ij->i", m, vn) >= p.min_normal_cos) & (terms.data_weight > 0)
    )
    j = np.flatnonzero(ok2)
    r2 = np.einsum("ij,ij->i", v[j] - c[j], m[j])  # + = FLAME önde; − n·x ile aynı yön değil: r + m·x
    A2 = sp.csr_matrix(
        (m[j].reshape(-1), (np.repeat(np.arange(len(j)), 3), (3 * j[:, None] + np.arange(3)).reshape(-1))),
        shape=(len(j), 3 * nv),
    )
    G2 = None
    if rigid_center is not None:  # c' = c + ω × (c − o) + τ  →  ∂r/∂ω = −(c − o) × m, ∂r/∂τ = −m
        G2 = -np.concatenate([np.cross(c[j] - rigid_center, m[j]), m[j]], axis=1)
    rows.append(_Rows(A2, r2, terms.data_weight[j] * _huber_w(r2, p.huber_mm), G2))
    info = {
        "scan_to_flame": len(idx),
        "flame_to_scan": len(j),
        "residual_mm": float(np.median(np.abs(np.concatenate([r1, r2]))))
        if len(idx) + len(j)
        else float("nan"),
    }
    return rows, info


def _tangent_frames(n: np.ndarray) -> np.ndarray:
    """(N, 2, 3) normale dik iki birim vektör."""
    helper = np.where(np.abs(n[:, [0]]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    t1 = np.cross(n, helper)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
    return np.stack([t1, np.cross(n, t1)], axis=1)


def camera_plane_dirs(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(L, 2, 3) noktanın kamera görüntüsündeki kaymasının doğrultuları: aᵤ = R₀ − (x/z) R₂, aᵥ = R₁ − (y/z) R₂
    (X_c = R X + t). aᵤ · d, d yer değiştirmesinin görüntüde yarattığı kaymadır, noktanın derinliğinde uzunluk
    birimiyle (izdüşümün türevi × z/f). Boş uzayı kamera ışınıdır: ışın boyunca hareket görüntüde yer değiştirmez."""
    xc = np.asarray(points, np.float64) @ R.T + t
    ratio = xc[:, :2] / xc[:, 2:3]  # (L, 2)
    return R[None, :2, :] - ratio[:, :, None] * R[None, 2:3, :]


def front_camera_pnp(
    points: np.ndarray, mp_indices: np.ndarray, observation: Any, camera: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Ön fotoğrafın kamerası (R, t, rapor): Yol 1'in son yüzeyindeki noktalardan tek görünüm PnP'si, Yol 1'in ön
    kamerasından (K ve başlangıç) yerel iyileştirme. Burun yalnız FRONT_PNP_NOSE_ANCHORS_MP ile girer; artığı
    3 × medyanı (en az 3 px) aşan nokta bir kez ayıklanır. Tutmazsa None."""
    import cv2

    from app.pipeline.flame.embedding import NOSE_MP_SET

    if getattr(observation, "source", "mediapipe") != "mediapipe":
        return None
    K = np.asarray(camera["K"], np.float64)
    R0, t0 = np.asarray(camera["R"], np.float64), np.asarray(camera["t"], np.float64).reshape(3)
    obs2d = np.asarray(observation.landmarks_px, np.float64)[mp_indices]
    nose_shape = sorted(NOSE_MP_SET - set(FRONT_PNP_NOSE_ANCHORS_MP))
    sel = np.isfinite(obs2d).all(axis=1) & ~np.isin(mp_indices, nose_shape)
    if getattr(observation, "valid", None) is not None:
        sel &= np.asarray(observation.valid)[mp_indices]
    pts = np.asarray(points, np.float64)

    def solve(use: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        if int(use.sum()) < FRONT_PNP_MIN_POINTS:
            return None
        ok, rvec, tvec = cv2.solvePnP(
            np.ascontiguousarray(pts[use]), np.ascontiguousarray(obs2d[use]), K, None,
            rvec=rvec.copy(), tvec=tvec.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
        )  # fmt: skip
        return (rvec, tvec) if ok and np.isfinite(tvec).all() and float(tvec[2, 0]) > 0.08 else None

    def residual(sol: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        proj = cv2.projectPoints(pts, sol[0], sol[1], K, None)[0].reshape(-1, 2)
        return np.linalg.norm(proj - obs2d, axis=1)

    sol = solve(sel, cv2.Rodrigues(R0)[0], t0.reshape(3, 1))
    if sol is None:
        return None
    res = residual(sol)
    keep = sel & (res <= max(3.0 * float(np.median(res[sel])), 3.0))
    if int(keep.sum()) < int(sel.sum()):
        refined = solve(keep, *sol)
        if refined is not None:
            sol, sel = refined, keep
    R = cv2.Rodrigues(sol[0])[0]
    t = sol[1].reshape(3)
    angle = float(np.degrees(np.arccos(np.clip((np.trace(R @ R0.T) - 1.0) / 2.0, -1.0, 1.0))))
    info = {
        "points": int(sel.sum()),
        "residual_px": round(float(np.median(residual(sol)[sel])), 2),
        "rotation_vs_fit_deg": round(angle, 2),
        "center_vs_fit_mm": round(float(np.linalg.norm(R.T @ t - R0.T @ t0)) * 1000.0, 1),
    }
    if angle > FRONT_PNP_MAX_ROTATION_DEG:
        return None
    return R, t, info


@dataclass
class LipStage:
    """Dudak aşamasının (2.7b) girdileri: A2'nin (alt yüz ifadesi) ve B'nin (ofset) terimleri."""

    terms_expr: SurfaceTerms
    terms_offset: SurfaceTerms
    rows: np.ndarray  # (L,) bool: ön fotoğrafa taşınan dudak noktaları (lm satırları, ilk L)
    info: dict[str, Any] = field(default_factory=dict)


def lower_face_mask(template: np.ndarray, faces: np.ndarray, emb: Any) -> np.ndarray:
    """(V,) [0, 1] dudak aşamasının ifade maskesi (FLAME şablonunda): subnasale'nin (MP 2) altında 1, subnasale ile
    iç göz köşeleri (MP 133, 362) arasının LIP_MASK_EYE_SHARE'inde 0."""
    tmpl = np.asarray(template, np.float64)
    tri = tmpl[np.asarray(faces, np.int64)[emb.face_indices]]
    pts = np.einsum("ki,kij->kj", np.asarray(emb.bary_coords, np.float64), tri)
    row = {int(m): i for i, m in enumerate(emb.mp_indices)}
    y_sub = pts[row[2], 1]
    y_eye = (pts[row[133], 1] + pts[row[362], 1]) / 2.0
    top = y_sub + LIP_MASK_EYE_SHARE * (y_eye - y_sub)
    return 1.0 - _smoothstep((tmpl[:, 1] - y_sub) / (top - y_sub))


def photo_targets(
    points: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, pixels: np.ndarray
) -> np.ndarray:
    """(L, 3) noktaların fotoğraftaki karşılığı: pikselin kamera ışını üstünde, noktanın kamera derinliğinde
    (X_c = R X + t). Pikseli sonlu olmayan nokta yerinde kalır."""
    pts = np.asarray(points, np.float64)
    px = np.asarray(pixels, np.float64)
    ok = np.isfinite(px).all(axis=1)
    homog = np.concatenate([np.where(ok[:, None], px, 0.0), np.ones((len(px), 1))], axis=1)
    rays = homog @ np.linalg.inv(K).T
    depth = (pts @ R.T + t)[:, 2:3]
    moved = (rays * depth / rays[:, 2:3] - t) @ R
    return np.where(ok[:, None], moved, pts)


def lip_stage(
    terms: SurfaceTerms,
    mp_indices: np.ndarray,
    normals: np.ndarray,
    observation: Any,
    camera: tuple[np.ndarray, np.ndarray, np.ndarray],
    expr_basis: np.ndarray,
    p: RegistrationParams,
) -> LipStage:
    """Dudak aşaması (2.7b). terms: aşama A'nınkiler (yüz noktaları Yol 1'de); mp_indices: lm satırlarının MediaPipe
    indeksleri; normals: (L, 3) Yol 1 yüzeyinin birim normali; observation: ön fotoğrafın yüz noktaları; camera:
    ön fotoğrafın (R, t, K)'sı (Yol 1'in son yüzeyiyle PnP); expr_basis: (V, 3, E) maskeli ifade tabanı.

    Kayıt yüz noktalarını Yol 1'deki yerinde tutunca Yol 1'in dudak hatası kayda geçiyordu. Set A'nın ön
    fotoğrafında Yol 1'in alt dudak noktaları (84, 314) 2,6–2,75 mm, 17 1,0 mm yukarıda; üst dudağın tepeleri (37,
    267) 1,4 mm aşağıda: model dudakları ince. Kayıtlı yüzeyde taramanın renginden (a*) bulunan alt dudak sınırı da
    noktaların 1,6–3,6 mm altındaydı; Set A'nın 45° fotoğrafları (kayıt kullanmaz) da aynı yönde.
      - Dudak noktaları (LIP_MP_SET) ön fotoğrafın yüz noktasında, kamera ışını boyunca serbest. Işını Yol 1
        normaline lip_oblique_deg'den eğik olanlar (köşeler, iç dudak) ışın boyunca Yol 1 derinliğine lip_ray ile
        bağlı.
      - Dudağı ifade bileşenleri kalınlaştırır, FLAME'in kendi biçiminde. Noktaları yalnız ofsetle çekmek kusur
        sayacında dudakta 2 sivri veriyordu: FLAME'in dudak kenarları 2,5–6,5 mm, 2,7 mm uzatma vertex aralığını
        eşitsizleştiriyor (fark Laplace'ının teğet bileşeni 1,1–1,4 mm, normal bileşeni 0,1–0,5 mm).
      - Şekil A'daki gibi sabit, ifade alt yüzde: şekil ve ifade birlikte çözülünce dudak hedefi bütün kafayı
        oynatıyordu (Set A'da kulak medyan 1,0–1,3 mm, alın 0,5 mm). Böyle alın, göz, kulak ve boyun A'daki gibi kalır
        (medyan 0,00–0,01 mm).
      - B'de dudak noktalarının ağırlığı lip_offset."""
    from app.pipeline.flame.embedding import LIP_MP_SET

    R, t, K = camera
    L = len(mp_indices)
    lips = np.isin(mp_indices, sorted(LIP_MP_SET))
    px = np.asarray(observation.landmarks_px, np.float64)[mp_indices].copy()
    valid = getattr(observation, "valid", None)
    if valid is not None:
        px[~np.asarray(valid, bool)[mp_indices]] = np.nan
    px[~lips] = np.nan
    rows = lips & np.isfinite(px).all(axis=1)
    tg0 = np.asarray(terms.lm_targets, np.float64)
    tg = photo_targets(tg0, R, t, K, px)
    dirs = np.asarray(terms.lm_dirs, np.float64).copy()
    dirs[rows] = camera_plane_dirs(tg[rows], R, t)
    ray = (-R.T @ t)[None] - tg0
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    angle = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", normals, ray)), 0.0, 1.0)))
    oblique = np.flatnonzero(rows & (angle >= p.lip_oblique_deg))
    depth_dirs = np.zeros((len(oblique), 2, 3))
    depth_dirs[:, 0] = ray[oblique]
    n_all = L + len(oblique)
    scale_expr = np.ones(n_all)
    scale_expr[L:] = p.lip_ray / p.landmark_shape if p.landmark_shape > 0 else 0.0
    scale_offset = np.ones(n_all)
    if p.landmark_offset > 0:
        scale_offset[:L][rows] = p.lip_offset / p.landmark_offset
        scale_offset[L:] = p.lip_ray / p.landmark_offset
    common = {
        **terms.__dict__,
        "basis": expr_basis,
        "coef0": np.zeros(expr_basis.shape[2]),
        "lm_faces": np.concatenate([terms.lm_faces, terms.lm_faces[oblique]]),
        "lm_bary": np.concatenate([terms.lm_bary, terms.lm_bary[oblique]]),
        "lm_targets": np.concatenate([tg, tg0[oblique]]),
        "lm_dirs": np.concatenate([dirs, depth_dirs]),
    }
    shift = np.linalg.norm(tg[rows] - tg0[rows], axis=1) * 1000.0
    shift_mm = [round(float(np.median(shift)), 2), round(float(shift.max()), 2)] if len(shift) else []
    info = {
        "landmarks": int(rows.sum()),
        "oblique": len(oblique),
        "target_shift_mm": shift_mm,
        "expressions": int(expr_basis.shape[2]),
    }
    return LipStage(
        SurfaceTerms(**{**common, "lm_scale": scale_expr}),
        SurfaceTerms(**{**common, "lm_scale": scale_offset}),
        rows,
        info,
    )


def _feature_rows(v: np.ndarray, faces: np.ndarray, terms: SurfaceTerms, weight: float) -> _Rows | None:
    """Yüz noktaları: gömülü noktanın Yol 1'deki yerinden lm_dirs doğrultularında kayması (mm, iki satır). Üçüncü
    doğrultu (kamera ışını ya da yüzey normali) serbest: orada yeri tarama verir."""
    import scipy.sparse as sp

    if terms.lm_faces is None or terms.lm_bary is None or terms.lm_targets is None or terms.lm_dirs is None:
        return None
    if weight <= 0 or len(terms.lm_faces) == 0:
        return None
    nv = len(v)
    tri = faces[terms.lm_faces]
    e = np.einsum("lk,lkc->lc", terms.lm_bary, v[tri])
    dirs = np.asarray(terms.lm_dirs, np.float64)  # (L, 2, 3)
    res = np.einsum("lac,lc->la", dirs, e - terms.lm_targets)  # (L, 2)
    L = len(res)
    # satır (l, a): Σ_k b_k a_la · x_{f_k}
    ri = np.repeat(np.arange(2 * L), 9)
    cols = np.repeat(3 * tri[:, :, None] + np.arange(3)[None, None, :], 2, axis=0).reshape(2 * L, 9)
    vals = (terms.lm_bary[:, None, :, None] * dirs[:, :, None, :]).reshape(2 * L, 9)
    A = sp.csr_matrix((vals.reshape(-1), (ri, cols.reshape(-1))), shape=(2 * L, 3 * nv))
    w = np.full(2 * L, float(weight))
    if terms.lm_scale is not None:
        w *= np.repeat(np.asarray(terms.lm_scale, np.float64), 2)
    return _Rows(A, res.reshape(-1), w)


def _scalp_points(terms: SurfaceTerms) -> np.ndarray | None:
    """Saç yüzeyinin vertex'leri (mm); saç ya da saç altı ağırlığı yoksa None."""
    if terms.hair_vertices is None or terms.scalp_weight is None or len(terms.hair_vertices) == 0:
        return None
    if not (terms.scalp_weight > 0).any():
        return None
    return np.asarray(terms.hair_vertices, np.float64) * 1000.0


def _scalp_rows(
    v: np.ndarray,
    faces: np.ndarray,
    terms: SurfaceTerms,
    hair_pts: np.ndarray,
    p: RegistrationParams,
    prev: np.ndarray | None,
    weight: float,
) -> tuple[_Rows | None, dict[str, Any], np.ndarray]:
    """Saç altı (mm): saç vertex'i en yakın FLAME noktasının en az scalp_margin_mm dışında (FLAME normali yönünde).
    Tek yönlü: ihlal eden saç vertex'i satır alır; önceki turda satır alan, payın scalp_hysteresis_mm içindeyken de
    alır (yoksa Newton adımı vertex'i sınırın öte yanına atıp terimi düşürür, sonraki adım geri getirir: salınım).
    Ağırlık FLAME üçgenindeki saç altı ağırlığıyla, en yakın vertex başına toplam weight. Dönen: satırlar, rapor ve
    satır alan saç vertex'leri (sonraki tura)."""
    import scipy.sparse as sp

    from app.pipeline.scan.hair import REACH_IN_M

    assert terms.scalp_weight is not None
    q, fid = _closest_on_mesh(v, faces, terms.face_ok, hair_pts)
    tri = faces[fid]
    bary = _barycentric(q, v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
    fn = _face_normals(v, faces)[fid]
    s = np.einsum("ij,ij->i", hair_pts - q, fn)  # + = saç FLAME'in dışında
    w = (bary * terms.scalp_weight[tri]).sum(axis=1)
    r = p.scalp_margin_mm - s  # + = ihlal
    near = (np.abs(s) <= REACH_IN_M * 1000.0) & (w > 0)
    act = near & (r > 0)
    if prev is not None:
        act |= near & prev & (r > -p.scalp_hysteresis_mm)
    info = {
        "scalp_hair_points": int(near.sum()),
        "scalp_violations": int((near & (r > 0)).sum()),
        "scalp_max_mm": round(float(r[near].max()), 2) if near.any() else 0.0,
    }
    idx = np.flatnonzero(act)
    if not len(idx):
        return None, info, act
    nearest_v = tri[idx, np.argmax(bary[idx], axis=1)]
    per_v = np.bincount(nearest_v, minlength=len(v)).astype(np.float64)
    # r = m − n · (h − q(v + x)) = r0 + Σ_k b_k n · x_{f_k}
    ri = np.repeat(np.arange(len(idx)), 9)
    cols = (3 * tri[idx][:, :, None] + np.arange(3)[None, None, :]).reshape(len(idx), 9)
    vals = (bary[idx][:, :, None] * fn[idx][:, None, :]).reshape(len(idx), 9)
    A = sp.csr_matrix((vals.reshape(-1), (ri, cols.reshape(-1))), shape=(len(idx), 3 * len(v)))
    return _Rows(A, r[idx], weight * w[idx] / per_v[nearest_v]), info, act


def _tangent_blocks(normals: np.ndarray, tangential: float, normal: float) -> np.ndarray:
    """(V, 3, 3) vertex başına tangential · (I − n nᵀ) + normal · n nᵀ."""
    nn = normals[:, :, None] * normals[:, None, :]
    return tangential * (np.eye(3)[None] - nn) + normal * nn


def _support(v: np.ndarray, tree: Any, p: RegistrationParams) -> np.ndarray:
    """(V,) [0, 1] kapsam: en yakın saçsız tarama noktasına uzaklık support_mm aralığında 1 → 0."""
    d, _ = tree.query(v, k=1)
    lo, hi = p.support_mm
    return 1.0 - _smoothstep((d - lo) / (hi - lo))


def _sym_operator(nv: int, pairs: np.ndarray) -> Any:
    """(3P, 3V): x_i − M x_ayna(i), M = diag(−1, 1, 1)."""
    import scipy.sparse as sp

    P = len(pairs)
    rows = np.repeat(np.arange(3 * P), 2)
    i, j = pairs[:, 0], pairs[:, 1]
    cols = np.stack(
        [(3 * i[:, None] + np.arange(3)).reshape(-1), (3 * j[:, None] + np.arange(3)).reshape(-1)], 1
    )
    mirror = np.tile(np.array([1.0, -1.0, -1.0]), P)  # −M = diag(1, −1, −1)
    vals = np.stack([np.ones(3 * P), mirror], 1)
    return sp.csr_matrix((vals.reshape(-1), (rows, cols.reshape(-1))), shape=(3 * P, 3 * nv))


def _cross_matrix(r: np.ndarray) -> np.ndarray:
    """(N, 3, 3) [r]×: [r]× ω = r × ω."""
    m = np.zeros((len(r), 3, 3))
    m[:, 0, 1], m[:, 0, 2] = -r[:, 2], r[:, 1]
    m[:, 1, 0], m[:, 1, 2] = r[:, 2], -r[:, 0]
    m[:, 2, 0], m[:, 2, 1] = -r[:, 1], r[:, 0]
    return m


@dataclass
class _Zone:
    """Bütün olarak taşınan bölge (aşama B): x_j ≈ G_j θ, ağırlık weight · zone_j; θ'ya köşegen öncül."""

    idx: np.ndarray  # (n,) vertex
    zone: np.ndarray  # (n,) (0, 1]
    G: np.ndarray  # (n, 3, k)
    prior: np.ndarray  # (k,)
    weight: float


def _eye_zone(zone: np.ndarray, weight: float) -> _Zone:
    """Göz: öteleme (kapak açıklığı ve çizgisi kapak oturtmasındaki gibi kalır)."""
    idx = np.flatnonzero(zone > 0)
    return _Zone(idx, zone[idx], np.broadcast_to(np.eye(3), (len(idx), 3, 3)).copy(), np.zeros(3), weight)


def _ear_zone(v: np.ndarray, zone: np.ndarray, weight: float, prior: float) -> _Zone:
    """Kulak: doğrusallaştırılmış benzerlik, θ = (s, ω, t): x = s r + ω × r + t, r = v − bölge merkezi (mm).
    Katlanamaz; kulağın yeri, açısı ve boyu taramaya oturur, kıvrımları FLAME'den kalır."""
    idx = np.flatnonzero(zone > 0)
    w = zone[idx]
    r = v[idx] - (w[:, None] * v[idx]).sum(axis=0) / w.sum()
    G = np.concatenate(
        [r[:, :, None], -_cross_matrix(r), np.broadcast_to(np.eye(3), (len(idx), 3, 3))], axis=2
    )
    pri = np.concatenate([np.full(4, prior * ZONE_ARM_MM**2), np.zeros(3)])
    return _Zone(idx, w, G, pri, weight)


def register_surface(
    base: np.ndarray,
    faces: np.ndarray,
    terms: SurfaceTerms,
    scan_points: np.ndarray,
    scan_normals: np.ndarray,
    params: RegistrationParams | None = None,
) -> RegistrationResult:
    """Mesh'i (base + basis · Δβ + ofset) tarama noktalarına kaydeder. Bütün girdiler aynı çerçevede, metre."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from scipy.spatial import cKDTree

    p = params or RegistrationParams()
    t0 = time.perf_counter()
    nv, K = len(base), terms.basis.shape[2]
    v0 = np.asarray(base, np.float64) * 1000.0  # mm
    B = (np.asarray(terms.basis, np.float64) * 1000.0).reshape(3 * nv, K)
    pts_all = np.asarray(scan_points, np.float64) * 1000.0
    nrm_all = np.asarray(scan_normals, np.float64)
    feat = terms
    if terms.lm_targets is not None:
        feat = SurfaceTerms(
            **{**terms.__dict__, "lm_targets": np.asarray(terms.lm_targets, np.float64) * 1000.0}
        )
    tree = cKDTree(pts_all)
    hair_pts = _scalp_points(terms) if p.scalp > 0 or p.scalp_shape > 0 else None
    scalp_prev: np.ndarray | None = None
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(len(pts_all), min(STAGE_A_POINTS, len(pts_all)), replace=False))
    lap = uniform_laplacian(faces, nv)
    sym = _sym_operator(nv, terms.sym_pairs) if terms.sym_pairs is not None and len(terms.sym_pairs) else None
    report: dict[str, Any] = {"points": len(pts_all), "stage_a": [], "stage_b": []}
    if hair_pts is not None:
        report["scalp_before"] = _scalp_rows(v0, faces, terms, hair_pts, p, None, 1.0)[1]

    # ---- aşama A: şekil (+ isteğe bağlı katı düzeltme)
    coef0 = np.asarray(terms.coef0, np.float64)
    R_acc, t_acc = np.eye(3), np.zeros(3)  # taramanın katı düzeltmesi (mm)
    center = pts_all.mean(axis=0) if p.rigid else None
    # eşleşmeden bağımsız düzenleyiciler, δ = Δβ'nın adımına göre: ½ δᵀ H_reg δ + δᵀ H_reg Δβ (+ öncül)
    anchor_w = 1.0 - _support(v0, tree, p)
    B3 = B.reshape(nv, 3, K)
    blocks = _tangent_blocks(_vertex_normals(v0, faces), p.shape_tangential, 0.0)
    blocks += (p.anchor_shape * anchor_w)[:, None, None] * np.eye(3)[None]  # zayıf bölge: Yol 1'den ayrılma
    H_reg = B.T @ np.einsum("vij,vjk->vik", blocks, B3).reshape(3 * nv, K)
    if sym is not None:
        SB = sym @ B
        H_reg += p.symmetry * SB.T @ SB
    for zone, balls in zip(terms.eye_zones, terms.eye_balls, strict=True):  # göz bölgesi bütün olarak
        z = np.flatnonzero(zone > 0)
        D = B3[z] - B3[balls].mean(axis=0)[None]  # (n, 3, K): göz küresi ortalamasına göre
        H_reg += p.eye_rigid_shape * np.einsum("n,nck,ncl->kl", zone[z], D, D)
    terms_a = terms
    if terms.shape_weight is not None:
        terms_a = SurfaceTerms(**{**terms.__dict__, "data_weight": terms.data_weight * terms.shape_weight})

    dcoef = np.zeros(K)
    scalp_prev_a: np.ndarray | None = None
    for it in range(p.shape_iters):
        pts = pts_all[sub] @ R_acc.T + t_acc
        nrm = nrm_all[sub] @ R_acc.T
        tpts, tnrm = pts_all @ R_acc.T + t_acc, nrm_all @ R_acc.T
        tree_it = tree if not p.rigid else cKDTree(tpts)
        v = v0 + (B @ dcoef).reshape(nv, 3)
        max_dist = p.max_dist_mm[0] if it < 3 else p.max_dist_mm[1]
        rows, info = _data_rows(v, faces, terms_a, pts, nrm, tree_it, tpts, tnrm, p, max_dist, center)
        fr = _feature_rows(v, faces, feat, p.landmark_shape)
        if fr is not None:
            rows.append(fr)
        if hair_pts is not None and p.scalp_shape > 0:
            sr, s_info, scalp_prev_a = _scalp_rows(v, faces, terms, hair_pts, p, scalp_prev_a, p.scalp_shape)
            info = {**info, **s_info}
            if sr is not None:
                rows.append(sr)
        n_x = K + (6 if p.rigid else 0)
        H = np.zeros((n_x, n_x))
        g = np.zeros(n_x)
        for rw in rows:
            J = rw.A @ B  # (R, K)
            if p.rigid:  # yüz noktası satırları taramaya bağlı değil: katı sütunları sıfır
                J = np.concatenate([J, rw.G if rw.G is not None else np.zeros((len(rw.r), 6))], axis=1)
            H += J.T @ (J * rw.w[:, None])
            g += J.T @ (rw.w * rw.r)
        # öncül: β = coef0 + dcoef + δ
        H[:K, :K] += p.shape_prior * np.eye(K) + H_reg
        g[:K] += p.shape_prior * (coef0 + dcoef) + H_reg @ dcoef
        if p.rigid:
            arm = 100.0
            H[K : K + 3, K : K + 3] += p.rigid_prior * arm**2 * np.eye(3)
            H[K + 3 :, K + 3 :] += p.rigid_prior * np.eye(3)
            # öncül birikmiş düzeltmeye göre değil, adım başına: küçük adımlar (Procrustes'ten ayrılma terimi yok)
        step = np.linalg.solve(H + 1e-9 * np.eye(n_x), -g)
        dcoef = np.clip(coef0 + dcoef + step[:K], -p.shape_clamp, p.shape_clamp) - coef0
        if p.rigid:
            dR = _rodrigues(step[K : K + 3])
            R_acc = dR @ R_acc
            t_acc = dR @ (t_acc - center) + center + step[K + 3 :] if center is not None else t_acc
        report["stage_a"].append(info)
    v_a = v0 + (B @ dcoef).reshape(nv, 3)

    # ---- aşama B: ofset
    pts_b = pts_all @ R_acc.T + t_acc
    nrm_b = nrm_all @ R_acc.T
    tree_b = cKDTree(pts_b) if p.rigid else tree
    vn_a = _vertex_normals(v_a, faces)
    anchor_b = 1.0 - _support(v_a, tree_b, p)
    # sabit (eşleşmeden bağımsız) düzenleyiciler: x = ofset (3V) + bölge hareketleri (göz: öteleme, kulak: benzerlik)
    zones = [_eye_zone(z, p.eye_rigid) for z in terms.eye_zones]
    zones += [_ear_zone(v_a, z, p.ear_rigid, p.zone_prior) for z in terms.ear_zones]
    zone_cols = np.cumsum([3 * nv] + [zn.G.shape[2] for zn in zones])
    n_x = int(zone_cols[-1])
    L3 = sp.kron(lap, sp.identity(3), format="csr")
    blocks = _tangent_blocks(vn_a, p.tangential, p.normal_ridge)
    blocks += (p.anchor_offset * anchor_b)[:, None, None] * np.eye(3)[None]
    bi = (3 * np.arange(nv)[:, None, None] + np.arange(3)[None, :, None]).repeat(3, axis=2)
    bj = (3 * np.arange(nv)[:, None, None] + np.arange(3)[None, None, :]).repeat(3, axis=1)
    reg = p.laplacian * (L3.T @ L3) + sp.csr_matrix(
        (blocks.reshape(-1), (bi.reshape(-1), bj.reshape(-1))), shape=(3 * nv, 3 * nv)
    )
    if sym is not None:
        reg = reg + p.symmetry * (sym.T @ sym)
    reg = sp.block_diag([reg, sp.csr_matrix((n_x - 3 * nv, n_x - 3 * nv))], format="csr")
    for zn, off in zip(zones, zone_cols[:-1], strict=True):  # w · zone_j · |x_j − G_j θ|² + θᵀ diag(öncül) θ
        n, k = zn.G.shape[0], zn.G.shape[2]
        rr = np.arange(3 * n)
        E = sp.csr_matrix(
            (
                np.concatenate([np.ones(3 * n), -zn.G.reshape(-1)]),
                (
                    np.concatenate([rr, np.repeat(rr, k)]),
                    np.concatenate(
                        [(3 * zn.idx[:, None] + np.arange(3)).reshape(-1), off + np.tile(np.arange(k), 3 * n)]
                    ),
                ),
            ),
            shape=(3 * n, n_x),
        )
        reg = reg + E.T @ sp.diags(np.repeat(zn.weight * zn.zone, 3)) @ E
        reg = reg + sp.csr_matrix((zn.prior, (off + np.arange(k), off + np.arange(k))), shape=(n_x, n_x))
    x = np.zeros(n_x)
    for it in range(p.offset_iters):
        v = v_a + x[: 3 * nv].reshape(nv, 3)
        max_dist = p.max_dist_mm[1]
        rows, info = _data_rows(v, faces, terms, pts_b, nrm_b, tree_b, pts_b, nrm_b, p, max_dist, None)
        fr = _feature_rows(v, faces, feat, p.landmark_offset)
        if fr is not None:
            rows.append(fr)
        if hair_pts is not None and p.scalp > 0:
            sr, s_info, scalp_prev = _scalp_rows(v, faces, terms, hair_pts, p, scalp_prev, p.scalp)
            info = {**info, **s_info}
            if sr is not None:
                rows.append(sr)
        H = reg.copy()
        g = reg @ x  # düzenleyiciler x'te: gradyan reg · x
        for rw in rows:
            A = sp.hstack([rw.A, sp.csr_matrix((rw.A.shape[0], n_x - 3 * nv))], format="csr")
            H = H + A.T @ sp.diags(rw.w) @ A
            g = g + A.T @ (rw.w * rw.r)
        step = spla.spsolve(H.tocsc() + 1e-9 * sp.identity(n_x, format="csc"), -g)
        x = x + step
        report["stage_b"].append(info)
    v_b = v_a + x[: 3 * nv].reshape(nv, 3)
    if hair_pts is not None:
        report["scalp_after"] = _scalp_rows(v_b, faces, terms, hair_pts, p, None, 1.0)[1]
    theta = [x[a:b] for a, b in pairwise(zone_cols)]
    eye_t = theta[: len(terms.eye_zones)]
    ear_m = [
        {
            "scale_pct": round(100.0 * float(t[0]), 2),
            "rotation_deg": round(float(np.degrees(np.linalg.norm(t[1:4]))), 2),
            "translation_mm": round(float(np.linalg.norm(t[4:])), 2),
        }
        for t in theta[len(terms.eye_zones) :]
    ]

    ang = float(np.degrees(np.arccos(np.clip((np.trace(R_acc) - 1) / 2, -1, 1))))
    report.update(
        seconds=round(time.perf_counter() - t0, 2),
        shape_change=float(np.linalg.norm(dcoef)),
        shape_clamped=int((np.abs(coef0 + dcoef) >= p.shape_clamp - 1e-9).sum()),
        offset_p99_mm=float(np.percentile(np.linalg.norm(v_b - v_a, axis=1), 99)),
        offset_max_mm=float(np.linalg.norm(v_b - v_a, axis=1).max()),
        eye_translation_mm=[[round(float(c), 3) for c in t] for t in eye_t],
        ear_motion=ear_m,
        flipped_vs_base=flipped_faces(v0, v_b, faces),
    )
    return RegistrationResult(
        vertices=(v_b / 1000.0).astype(np.float32),
        coef=coef0 + dcoef,
        offsets=(v_b - v_a) / 1000.0,
        rigid_deg=ang,
        rigid_mm=float(np.linalg.norm(t_acc)),
        report=report,
    )


# ---------------------------------------------------------------- FLAME ve tarama


def _hair_share(v: np.ndarray, points: np.ndarray, hair: np.ndarray) -> np.ndarray:
    """(V,) vertex çevresindeki (HAIR_REGION_RADIUS_M) oylanmış tarama noktalarında saç payı; nokta yoksa 0."""
    from scipy.spatial import cKDTree

    voted = np.isfinite(hair)
    with np.errstate(invalid="ignore"):
        is_hair = voted & (hair >= HAIR_VOTE_MAX)
    n_all = cKDTree(points[voted]).query_ball_point(v, HAIR_REGION_RADIUS_M, return_length=True)
    n_hair = (
        cKDTree(points[is_hair]).query_ball_point(v, HAIR_REGION_RADIUS_M, return_length=True)
        if is_hair.any()
        else np.zeros(len(v))
    )
    return np.asarray(n_hair, np.float64) / np.maximum(np.asarray(n_all, np.float64), 1.0)


def camera_visibility(v: np.ndarray, faces: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """(V,) vertex'i gören kamera sayısı: normal kameraya dönük ve aradaki mesh örtmüyor. Göz küreleri örtmez."""
    import open3d as o3d

    from app.pipeline.fitting.eyelids import EYEBALL_FIRST_VERTEX

    v = np.asarray(v, np.float64)
    head = (faces < EYEBALL_FIRST_VERTEX).all(axis=1)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(v, np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(faces[head], np.uint32)),
    )
    vn = _vertex_normals(v, faces)
    count = np.zeros(len(v), np.int64)
    for c in np.asarray(centers, np.float64):
        d = v - c
        dist = np.linalg.norm(d, axis=1)
        u = d / np.maximum(dist, 1e-12)[:, None]
        rays = np.concatenate([np.broadcast_to(c, v.shape), u], axis=1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        count += ((np.einsum("ij,ij->i", vn, u) < 0.0) & (hit >= dist - VISIBILITY_TOL_M)).astype(np.int64)
    return count


def eye_zones(template: np.ndarray, j_regressor: np.ndarray) -> list[np.ndarray]:
    """Göz başına (V,) [0, 1] göz bölgesi (kişinin sağı, solu): kapaklar ve o gözün küresi 1, kaşa ve yanağa
    doğru söner. Şablonda tanımlı; bütün kişilerde aynı vertex'ler."""
    from app.pipeline.fitting.eyelids import EYEBALL_FIRST_VERTEX, EYEBALL_VERTICES, EYES, _ellipse

    zones = []
    lo, hi = EYE_ZONE_RATIO
    b0, b1 = EYE_ZONE_BACK_M
    for eye in EYES:
        ratio, depth = _ellipse(template, j_regressor, eye)
        w = _smoothstep((hi - ratio) / (hi - lo)) * _smoothstep((depth - b0) / (b1 - b0))
        w[EYEBALL_FIRST_VERTEX:] = 0.0
        w[EYEBALL_VERTICES[eye]] = 1.0
        zones.append(w)
    return zones


def scan_landmarks_cached(work: Path, cams: list[ScanCamera]) -> Any:
    """Üçgenlenmiş yüz noktaları; iş klasöründe önbellek (LANDMARKS_FILE)."""
    from app.pipeline.scan.align import ScanLandmarks, scan_landmarks

    path = Path(work) / LANDMARKS_FILE
    if path.exists():
        return ScanLandmarks.load(path)
    lm = scan_landmarks(Path(work) / "images", cams)
    lm.save(path)
    return lm


def _region_names() -> np.ndarray:
    """(V,) bölge adı: ölçümün bölgeleri + çene, göz küresi, tepe (y > 0), diğer."""
    from app.eval.likeness import REGIONS, flame_region_labels
    from app.pipeline.flame.model import load_flame_data

    labels = flame_region_labels()
    tmpl = load_flame_data().v_template.astype(np.float64)
    x, y, z = np.abs(tmpl[:, 0]), tmpl[:, 1], tmpl[:, 2]
    names = np.array([REGIONS[i] if i >= 0 else "" for i in labels], dtype=object)
    names[(names == "") & (np.arange(len(tmpl)) >= 3931)] = "goz_kuresi"
    names[(names == "") & (x < 0.035) & (y < -0.058) & (y >= -0.09) & (z > 0.02)] = "cene"
    names[(names == "") & (y > 0.0)] = "tepe"
    names[names == ""] = "diger"
    return names


def surface_report(
    v: np.ndarray, faces: np.ndarray, pts: np.ndarray, nrm: np.ndarray, knn: int = 8, cover_mm: float = 3.0
) -> dict[str, dict[str, float]]:
    """Bölge başına FLAME vertex'inden saçsız taramanın yerel düzlemine işaretli uzaklık (+ = tarama önde), mm:
    kapsanan pay (en yakın nokta ≤ cover_mm), |d| medyanı ve p90, işaretli medyan."""
    from scipy.spatial import cKDTree

    names = _region_names()
    vn = _vertex_normals(v, faces)
    dk, nn = cKDTree(pts).query(v, k=knn)
    c = pts[nn].mean(axis=1)
    sd = np.einsum("ij,ij->i", c - v, vn) * 1000.0
    cov = dk[:, 0] * 1000.0 <= cover_mm
    out: dict[str, dict[str, float]] = {}
    for name in dict.fromkeys(names):
        m = names == name
        mc = m & cov
        out[str(name)] = {
            "cover": round(float(cov[m].mean()), 3),
            "abs_median_mm": round(float(np.median(np.abs(sd[mc]))), 3) if mc.any() else float("nan"),
            "abs_p90_mm": round(float(np.percentile(np.abs(sd[mc]), 90)), 3) if mc.any() else float("nan"),
            "signed_median_mm": round(float(np.median(sd[mc])), 3) if mc.any() else float("nan"),
        }
    return out


@dataclass
class Prepared:
    """register_surface girdileri ve rapor için yan bilgiler (kanonik çerçeve, metre)."""

    base: np.ndarray  # (V, 3) Yol 1
    faces: np.ndarray
    terms: SurfaceTerms
    points: np.ndarray  # (N, 3) saçsız, vokselde ortalanmış tarama noktaları
    normals: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)
    hair: Any = None  # hair.HairSurface (Faz 2.8); çıkarılamadıysa None
    lips: LipStage | None = None  # dudak aşaması (2.7b); kurulamadıysa None (dudak noktaları Yol 1'de)


def prepare_registration(
    fit: Any, work: Path, params: RegistrationParams | None = None, front_observation: Any = None
) -> Prepared:
    """Yol 1 oturtması (FitResult, kapaklarla) + tarama iş klasörü → kayıt girdileri. front_observation: ön
    fotoğrafın yüz noktaları (landmarks.FaceObservation); yoksa yüz noktası kısıtı Yol 1'in ön kamerasıyla.

    İş klasöründe gereken: sparse_txt/ (poz modeli), images/, dense/head.ply, dense/fused.ply(.vis). Saç
    maskeleri ve üçgenlenmiş yüz noktaları yoksa üretilip önbelleğe yazılır."""
    import json

    from app.config import REPO_ROOT
    from app.pipeline.fitting.eyelids import EYEBALL_FIRST_VERTEX, EYEBALL_VERTICES, EYES
    from app.pipeline.flame.embedding import (
        CONTOUR_MP_SET,
        EYE_MP_SET,
        compute_mirror_map,
        load_mp_flame_embedding,
    )
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.scan.align import align_landmarks
    from app.pipeline.scan.dense import read_text_model
    from app.pipeline.texture.projection import flame_ear_region

    p = params or RegistrationParams()
    t0 = time.perf_counter()
    work = Path(work)
    if getattr(fit, "shape_params", None) is None or getattr(fit, "frame_rotation", None) is None:
        raise ValueError("oturtmanın şekil katsayıları ya da çerçevesi yok (şablon?)")
    base = np.asarray(fit.vertices, np.float64)
    faces = np.asarray(fit.faces, np.int64)
    cams = read_text_model(work / "sparse_txt")
    scan = load_scan_points(work, cams)
    lm = scan_landmarks_cached(work, cams)
    al = align_landmarks(lm, base, faces)
    if not al.residual_mm <= SCAN_ALIGN_MAX_RESIDUAL_MM:
        raise ValueError(f"tarama oturtmaya hizalanamadı: yüz noktası artığı {al.residual_mm:.2f} mm")
    skin = scan.skin()
    pts, nrm = voxel_points(al.apply(scan.points[skin]), scan.normals[skin] @ al.R.T)
    hair_share = _hair_share(base, al.apply(scan.points), scan.hair)

    data = load_flame_data()
    K = min(len(fit.shape_params), 300)
    R = np.asarray(fit.frame_rotation, np.float64)
    basis = float(fit.scale_factor) * np.einsum("vck,dc->vdk", data.shapedirs[:, :, :K].astype(np.float64), R)
    tmpl = data.v_template.astype(np.float64)
    zones = eye_zones(tmpl, data.j_regressor)
    ear = _smoothstep(np.asarray(flame_ear_region(tmpl), np.float64))
    ear[EYEBALL_FIRST_VERTEX:] = 0.0
    ears = [ear * (tmpl[:, 0] < 0), ear * (tmpl[:, 0] > 0)]  # kişinin sağı (−X), solu (+X)
    data_weight = 1.0 - np.max(np.stack(zones), axis=0)
    lo, hi = HAIR_REGION_SHARE
    data_weight *= 1.0 - _smoothstep((hair_share - lo) / (hi - lo))
    cam_centers = al.apply(np.stack([-c.R.T @ c.t for c in cams]))
    seen = camera_visibility(base, faces, cam_centers)
    data_weight *= _smoothstep(seen / VISIBLE_CAMERAS)
    data_weight[EYEBALL_FIRST_VERTEX:] = 0.0
    # Saç altı (Faz 2.8): veri almayan yer (veri ağırlığı düşük ya da yakında saçsız nokta yok: kafanın yanında FLAME
    # saçın 5–7 mm dışındayken saç payı 0, görünürlük tam; veri yine yok). Göz ve kulak bölgesi bütün olarak
    # taşınır, dışarıda.
    from scipy.spatial import cKDTree

    near_skin, _ = cKDTree(pts).query(base, k=1)
    lo_s, hi_s = p.support_mm
    support = 1.0 - _smoothstep((near_skin * 1000.0 - lo_s) / (hi_s - lo_s))
    scalp_weight = (1.0 - data_weight * support) * (1.0 - np.max(np.stack(zones), axis=0)) * (1.0 - ear)
    scalp_weight[EYEBALL_FIRST_VERTEX:] = 0.0
    hair = None
    try:
        from app.pipeline.fitting.eyelids import EYE_JOINT
        from app.pipeline.scan.hair import POISSON_FILE, observed_hair

        if scan.colors is None:
            raise RuntimeError("tarama noktalarında renk yok")
        joints = np.asarray(data.j_regressor, np.float64) @ base
        hair = observed_hair(
            work / "dense" / POISSON_FILE,
            al.apply,
            al.apply(scan.points),
            scan.hair,
            scan.colors,
            eye_centers=np.stack([joints[EYE_JOINT[e]] for e in EYES]),
            head_center=base[:EYEBALL_FIRST_VERTEX].mean(axis=0),
            camera_centers=cam_centers,
        )
    except Exception:
        log.exception("taramanın saç yüzeyi çıkarılamadı: kayıt saç altı terimsiz, model saçsız")
    names = _region_names() if p.region_weights or p.shape_region_weights else None
    for name, w in p.region_weights:
        data_weight[names == name] *= float(w)
    # aşama A'da kulak verisi yok: FLAME'in kulak bileşenleri taramadaki kulağa oturmuyor; β'yı sınıra itip
    # görülmeyen kulak arkasını katlıyor (Set A: 7 bileşen ±3'te, 41 ters üçgen). Kulak aşama B'de bütün olarak.
    shape_weight = 1.0 - ear
    if p.shape_region_weights:
        for name, w in p.shape_region_weights:
            shape_weight[names == name] = float(w)
    face_ok = (faces < EYEBALL_FIRST_VERTEX).all(axis=1)

    # Yüz noktaları Yol 1'deki yerlerinde, üçüncü doğrultuda serbest (kontur noktaları görünüme göre kayar: yalnız
    # çene ucu girer):
    #   - Gözler ve çene ucu ön fotoğrafın görüntüsünde (ışın boyunca serbest). Göz bölgesi bütün olarak taşınır,
    #     derinliği çevresinden gelir; çene ucu ön görünümde konturdur, yüzey değişince noktası yüzeyde kayar.
    #   - Burun ve dudak Yol 1 yüzeyinin teğet düzleminde (normal boyunca serbest). Eğik bakılan noktada ışın yüzeye
    #     teğet: ışın boyunca serbestlik dudak köşelerini, burun kanatlarını yüzeyde 1–2 mm kaydırıyordu (Set A).
    # Set B (11 Aralık): yalnız teğet düzlem (ağırlık 5) profil 0,81 / yüz noktası 1,78 mm; bütün noktalar ön
    # görüntüde 1,06 / 1,71; bu ayrım 0,64 / 1,67.
    emb = load_mp_flame_embedding()
    use = ~np.isin(emb.mp_indices, sorted(CONTOUR_MP_SET - {152}))
    lm_faces, lm_bary = emb.face_indices[use], emb.bary_coords[use].astype(np.float64)
    lm_targets = np.einsum("lk,lkc->lc", lm_bary, base[faces[lm_faces]])
    vn = _vertex_normals(base, faces)
    lm_n = np.einsum("lk,lkc->lc", lm_bary, vn[faces[lm_faces]])
    lm_n /= np.maximum(np.linalg.norm(lm_n, axis=1, keepdims=True), 1e-12)
    lm_dirs = _tangent_frames(lm_n)
    front = (getattr(fit, "all_cameras", None) or {}).get("front")
    front_info: dict[str, Any] = {"source": "tangent"}
    if front is not None:
        R_f, t_f = np.asarray(front["R"], np.float64), np.asarray(front["t"], np.float64).reshape(3)
        front_info = {"source": "fit"}
        if front_observation is not None:
            solved = front_camera_pnp(lm_targets, emb.mp_indices[use], front_observation, front)
            if solved is not None:
                R_f, t_f, front_info = solved[0], solved[1], {"source": "pnp", **solved[2]}
            else:
                log.warning("ön fotoğrafın PnP'si tutmadı: yüz noktaları Yol 1'in ön kamerasıyla tutuluyor")
        ray = np.isin(emb.mp_indices[use], sorted(EYE_MP_SET | {152}))
        lm_dirs[ray] = camera_plane_dirs(lm_targets[ray], R_f, t_f)
    else:
        log.warning("Yol 1 oturtmasında ön kamera yok: yüz noktaları teğet düzlemde tutuluyor")

    regions = json.loads((REPO_ROOT / "shared" / "flame_regions.json").read_text(encoding="utf-8"))["regions"]
    nose = np.asarray(regions["nose_all"], np.int64)
    mirror = np.asarray(compute_mirror_map(), np.int64)
    terms = SurfaceTerms(
        basis=basis,
        coef0=np.asarray(fit.shape_params[:K], np.float64),
        data_weight=data_weight,
        shape_weight=shape_weight,
        face_ok=face_ok,
        eye_zones=zones,
        eye_balls=[np.arange(len(base))[EYEBALL_VERTICES[e]] for e in EYES],
        ear_zones=ears,
        sym_pairs=np.stack([nose, mirror[nose]], axis=1),
        lm_faces=lm_faces,
        lm_bary=lm_bary,
        lm_targets=lm_targets,
        lm_dirs=lm_dirs,
        hair_vertices=None if hair is None else hair.vertices,
        hair_faces=None if hair is None else hair.faces,
        scalp_weight=None if hair is None else scalp_weight,
    )
    # Dudak aşaması (2.7b): ön fotoğrafın PnP kamerasıyla; katı düzeltme açıksa yok (A'nın düzeltmesi A2 ve B'ye
    # taşınmaz).
    lips: LipStage | None = None
    lip_info: dict[str, Any] = {"used": False}
    if p.lip_expressions > 0 and not p.rigid and front_info.get("source") == "pnp":
        try:
            n_expr = min(p.lip_expressions, data.shapedirs.shape[2] - 300)
            if n_expr <= 0:
                raise ValueError("FLAME tabanında ifade bileşeni yok")
            expr = float(fit.scale_factor) * np.einsum(
                "vck,dc->vdk", data.shapedirs[:, :, 300 : 300 + n_expr].astype(np.float64), R
            )
            expr[EYEBALL_FIRST_VERTEX:] = 0.0
            expr *= lower_face_mask(tmpl, faces, emb)[:, None, None]
            camera = (R_f, t_f, np.asarray(front["K"], np.float64))
            lips = lip_stage(terms, emb.mp_indices[use], lm_n, front_observation, camera, expr, p)
            lip_info = {"used": True, **lips.info}
        except Exception:
            log.exception("dudak aşaması kurulamadı: dudak noktaları Yol 1'in yerinde kalıyor")
    elif p.lip_expressions > 0:
        log.warning("dudak aşaması yok (ön fotoğrafın PnP kamerası yok): dudak noktaları Yol 1'de kalıyor")
    info = {
        "alignment": {"residual_mm": round(al.residual_mm, 3), "points": al.used, "scale": al.scale},
        "scan": {
            "points": len(scan.points),
            "skin": int(skin.sum()),
            "hair_share": round(float(1.0 - skin.mean()), 3),
            "voxels": len(pts),
            "seconds": round(time.perf_counter() - t0, 1),
        },
        "features": int(use.sum()),
        "front_camera": front_info,
        "unseen_vertices": int((seen[:EYEBALL_FIRST_VERTEX] == 0).sum()),
        "hair_region_vertices": int((hair_share[:EYEBALL_FIRST_VERTEX] >= hi).sum()),
        "hair_surface": None if hair is None else hair.info,
        "lip_stage": lip_info,
    }
    return Prepared(base, faces, terms, pts, nrm, info, hair, lips)


def feature_drift(prep: Prepared, v: np.ndarray) -> dict[str, float]:
    """Yüz noktalarının Yol 1'e göre kayması (mm), medyan ve en büyük: kısıtlı düzlemde (lm_dirs) ve serbest
    doğrultuda (kamera ışını ya da yüzey normali)."""
    t = prep.terms
    if t.lm_faces is None or t.lm_bary is None or t.lm_targets is None or t.lm_dirs is None:
        return {}
    d = (
        np.einsum("lk,lkc->lc", t.lm_bary, np.asarray(v, np.float64)[prep.faces[t.lm_faces]]) - t.lm_targets
    ) * 1000
    dirs = np.asarray(t.lm_dirs, np.float64)
    plane = np.linalg.norm(np.einsum("lac,lc->la", dirs, d), axis=1)
    ray = np.cross(dirs[:, 0], dirs[:, 1])
    ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-12)
    free = np.abs(np.einsum("lc,lc->l", d, ray))
    return {
        "plane_median": round(float(np.median(plane)), 3),
        "plane_max": round(float(plane.max()), 3),
        "free_median": round(float(np.median(free)), 3),
        "free_max": round(float(free.max()), 3),
    }


@dataclass
class ScanFit:
    """register_fit çıktısı (kanonik çerçeve, metre)."""

    vertices: np.ndarray  # (5023, 3) float32 kayıtlı FLAME
    report: dict[str, Any]
    hair: Any = None  # hair.HairSurface: gözlenen saç yüzeyi (güven, renk, deri kanıtı); çıkarılamadıysa None


def register_stages(prep: Prepared, params: RegistrationParams | None = None) -> RegistrationResult:
    """Kayıt aşamaları. Dudak aşaması yoksa register_surface tek çağrı (A + B). Varsa A (şekil, yüz noktaları Yol
    1'de) → A2 (alt yüz ifadesi, dudak noktaları ön fotoğrafta) → B (ofset): her biri register_surface, bir öncekinin
    yüzeyinden. Rapor A'nın şekil, A2'nin ifade ve B'nin ofset bilgisini birleştirir."""
    import dataclasses

    p = params or RegistrationParams()
    if prep.lips is None:
        return register_surface(prep.base, prep.faces, prep.terms, prep.points, prep.normals, p)
    a = register_surface(
        prep.base, prep.faces, prep.terms, prep.points, prep.normals, dataclasses.replace(p, offset_iters=0)
    )
    a2 = register_surface(
        a.vertices.astype(np.float64), prep.faces, prep.lips.terms_expr, prep.points, prep.normals,
        dataclasses.replace(p, offset_iters=0),
    )  # fmt: skip
    b = register_surface(
        a2.vertices.astype(np.float64), prep.faces, prep.lips.terms_offset, prep.points, prep.normals,
        dataclasses.replace(p, shape_iters=0),
    )  # fmt: skip
    report = {
        **b.report,
        "stage_a": a.report["stage_a"],
        "stage_lip": a2.report["stage_a"],
        "shape_change": a.report["shape_change"],
        "shape_clamped": a.report["shape_clamped"],
        "lip_expression_change": round(float(a2.report["shape_change"]), 3),
        "lip_expression_clamped": a2.report["shape_clamped"],
        "seconds": round(a.report["seconds"] + a2.report["seconds"] + b.report["seconds"], 2),
        "flipped_vs_base": flipped_faces(prep.base, b.vertices.astype(np.float64), prep.faces),
    }
    if "scalp_before" in a.report:
        report["scalp_before"] = a.report["scalp_before"]
    return RegistrationResult(b.vertices, a.coef, b.offsets, a.rigid_deg, a.rigid_mm, report)


def lip_residual(prep: Prepared, v: np.ndarray) -> list[float]:
    """Ön fotoğrafa taşınan dudak noktalarının hedefe artığı (mm, kamera düzleminde): medyan ve en büyük."""
    if prep.lips is None or not prep.lips.rows.any():
        return []
    t = prep.lips.terms_offset
    rows = np.flatnonzero(prep.lips.rows)
    faces, bary, targets, dirs = t.lm_faces, t.lm_bary, t.lm_targets, t.lm_dirs
    assert faces is not None and bary is not None and targets is not None and dirs is not None
    e = np.einsum("lk,lkc->lc", bary[rows], np.asarray(v, np.float64)[prep.faces[faces[rows]]])
    r = np.linalg.norm(np.einsum("lac,lc->la", dirs[rows], e - targets[rows]), axis=1) * 1000.0
    return [round(float(np.median(r)), 3), round(float(r.max()), 3)]


def register_fit(
    fit: Any, work: Path, params: RegistrationParams | None = None, front_observation: Any = None
) -> ScanFit:
    """Yol 1 oturtması + tarama iş klasörü (+ ön fotoğrafın yüz noktaları) → kayıtlı vertex'ler, rapor ve taramanın
    saç yüzeyi. Hata olursa istisna: çağıran Yol 1'de kalır."""
    from app.pipeline.fitting.eyelids import keep_outside_eyeballs

    p = params or RegistrationParams()
    t0 = time.perf_counter()
    prep = prepare_registration(fit, work, p, front_observation)
    res = register_stages(prep, p)
    out = res.vertices.astype(np.float64)
    pushed = keep_outside_eyeballs(prep.base, out)
    report = {
        **res.report,
        **prep.info,
        "feature_drift_mm": feature_drift(prep, out),
        "lip_residual_mm": lip_residual(prep, out),
        "rigid_deg": round(res.rigid_deg, 3),
        "rigid_mm": round(res.rigid_mm, 3),
        "pushed_out_of_eyeballs": pushed,
        "regions_before": surface_report(prep.base, prep.faces, prep.points, prep.normals, p.knn),
        "regions_after": surface_report(out, prep.faces, prep.points, prep.normals, p.knn),
        "seconds_total": round(time.perf_counter() - t0, 1),
    }
    return ScanFit(out.astype(np.float32), report, prep.hair)
