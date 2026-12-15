"""MediaPipe (468/478 nokta) -> FLAME (5023 vertex) yüzey gömmesi ve anatomik bölgeler. Sahip: Ayhan.

Hazır üçüncü taraf gömme dosyası yerine (lisans belirsizliği olmaması için), FLAME şablonunun kendi
anatomik nirengi noktaları, simetri eşlemesi ve ince plaka spline (TPS) + en yakın üçgen izdüşümü ile
barycentric gömmeyi üretir ve `assets/precomputed/mp_to_flame_embedding.npz` olarak önbelleğe yazar.
"""

import copy
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from app.config import get_settings
from app.pipeline.flame.model import FLAME_VERTEX_COUNT, load_flame_data

log = logging.getLogger(__name__)

# `flame_source` etiketi eklenmeden önce üretilen gömmeler bu dosyadan üretilmişti
LEGACY_EMBEDDING_SOURCE = "generic_model.pkl"
# Üretim yöntemi değişince artar. Önbellek etiketi sürüm + kalibrasyon özetidir (embedding_tag()); etiket
# tutmayan (eski ya da etiketsiz) önbellek yeniden üretilir.
# 2: burun ve göz noktaları gerçek yüzlerden kalibre edildi (CALIBRATED_TEMPLATE_TARGETS)
# 3: çapraz/profil MediaPipe görünümleri için kolumella ayrı yüzey hedefleri (CALIBRATED_OBLIQUE_TARGETS)
# 4: 16 göz çevresi noktası FLAME'in gerçek göz açıklığından (flame_eye_contour_targets), kalibrasyondan değil
EMBEDDING_VERSION = 4
OBLIQUE_MIN_YAW = 20.0  # |yaw| > 20° MediaPipe görünümlerinde çapraz kolumella hedefleri kullanılır
OBLIQUE_COLUMELLA_MP: tuple[int, ...] = (1, 19, 94, 2)

# fmt: off
# Çok açılı oturtmada kullanılacak kararlı MediaPipe nokta alt kümesi (burun yoğun + göz + dudak + çene/kontur)
FITTING_MP_INDICES: tuple[int, ...] = (
    # Burun sırtı, ucu, kolumella ve kanatlar (24 yoğun nokta -> ağırlık x3.0)
    9, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2,
    98, 327, 129, 358, 49, 279, 79, 309, 114, 343, 122, 351, 198, 420,
    # Sağ ve sol göz çevresi (16 nokta -> ağırlık x1.5)
    33, 133, 159, 145, 158, 153, 173, 246,
    263, 362, 386, 374, 385, 380, 398, 466,
    # Üst ve alt dudak (14 nokta -> ağırlık x1.5)
    61, 291, 0, 17, 13, 14, 37, 267, 40, 270, 84, 314, 78, 308,
    # Çene ve yüz dış konturu (17 nokta -> ağırlık x0.5)
    152, 377, 400, 378, 379, 365, 397, 288, 361, 454,
    148, 176, 149, 150, 136, 172, 58, 132, 234,
)

NOSE_MP_SET = {
    9, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2,
    98, 327, 129, 358, 49, 279, 79, 309, 114, 343, 122, 351, 198, 420,
}
EYE_MP_SET = {
    33, 133, 159, 145, 158, 153, 173, 246,
    263, 362, 386, 374, 385, 380, 398, 466,
}
# Dudak: dış kontur (köşeler, üst dudağın tepeleri ve ortası, alt dudak) ve iç dudak (eval/likeness.LIP_MP ile aynı)
LIP_MP_SET = {61, 291, 0, 17, 13, 14, 37, 267, 40, 270, 84, 314, 78, 308}
EAR_JAW_ANCHOR_MP_SET = {234, 454, 132, 361, 152}
CONTOUR_MP_SET = {
    152, 377, 400, 378, 379, 365, 397, 288, 361, 454,
    148, 176, 149, 150, 136, 172, 58, 132, 234,
}
# fmt: on

# Gerçek yüzlerden ölçülmüş şablon konumları (FLAME 2023 Open şablon çerçevesi, metre): MediaPipe'ın gerçek
# fotoğraflarda koyduğu yer, sentetik çizimdeki TPS tahmininden burun sırtında ~7 mm, üst göz kapaklarında ~5 mm,
# kulak önü/tragion (234/454) noktalarında ~38 mm sapıyordu. Üreten: ml/calibrate_mp_embedding.py (89 kişi, stereo).
# Kişi verisi içermez: yalnız kişiler arası medyan konumlar.
# fmt: off
CALIBRATED_TEMPLATE_TARGETS: dict[int, tuple[float, float, float]] = {
    # Burun (orta hat x=0, çiftler aynaya göre simetrik)
    9: (0.0, 0.03589, 0.04988),
    168: (0.0, 0.02051, 0.05387),
    6: (0.0, 0.01301, 0.05961),
    197: (0.0, 0.00617, 0.06482),
    195: (0.0, 7e-05, 0.06959),
    5: (0.0, -0.00582, 0.07354),
    4: (0.0, -0.01263, 0.07419),
    1: (0.0, -0.01781, 0.06843),
    19: (0.0, -0.0206, 0.05816),
    94: (0.0, -0.02237, 0.05883),
    2: (0.0, -0.02388, 0.05896),
    98: (-0.01378, -0.02322, 0.05099),
    327: (0.01378, -0.02322, 0.05099),
    129: (-0.01739, -0.01706, 0.04793),
    358: (0.01739, -0.01706, 0.04793),
    49: (-0.01644, -0.01417, 0.05584),
    279: (0.01644, -0.01417, 0.05584),
    79: (-0.00862, -0.01788, 0.05644),
    309: (0.00862, -0.01788, 0.05644),
    114: (-0.0123, 0.00474, 0.0501),
    343: (0.0123, 0.00474, 0.0501),
    122: (-0.0047, 0.01175, 0.05838),
    351: (0.0047, 0.01175, 0.05838),
    198: (-0.01249, -0.00673, 0.06135),
    420: (0.01249, -0.00673, 0.06135),
    # 16 göz çevresi noktası burada değil: FLAME'in gerçek göz açıklığından gelir (flame_eye_contour_targets).
    # Kulak önü (tragion: 234/454), çene köşesi (gonion: 132/361, 58/288, 172/397), menton (152) ve dudak çapaları
    234: (-0.07279, 0.00199, -0.02537),
    454: (0.07279, 0.00199, -0.02537),
    132: (-0.06796, -0.03124, -0.02388),
    361: (0.06796, -0.03124, -0.02388),
    58: (-0.06192, -0.04887, -0.01813),
    288: (0.06192, -0.04887, -0.01813),
    172: (-0.05351, -0.0613, -0.00601),
    397: (0.05351, -0.0613, -0.00601),
    152: (0.0, -0.08324, 0.04858),
    61: (-0.02246, -0.04486, 0.04365),
    291: (0.02246, -0.04486, 0.04365),
    0: (0.0, -0.03772, 0.06177),
    17: (0.0, -0.05251, 0.05804),
}

# Çapraz ve profil (|yaw| > 20°) MediaPipe görünümlerinde kolumella noktalarının şablon hedefleri (metre).
# Ön-çapraz tek medyanda birleştiğinde ince kolumellayı sıyıran çapraz ışınlar uzak yanağa düşüp 19/94'ü
# subnasale dibine (z≈58 mm) gömüyor; 45°/90° MP noktaları kolumella tabanını +5-8 mm öne çekiyordu.
# Üreten: ml/calibrate_mp_embedding.py (89 kalibrasyon kişisi, stereo ışın üçgenlemesi; fei001-010 ve takım hariç).
CALIBRATED_OBLIQUE_TARGETS: dict[int, tuple[float, float, float]] = {
    1: (0.0, -0.01808, 0.07298),
    19: (0.0, -0.02143, 0.06916),
    94: (0.0, -0.02292, 0.06455),
    2: (0.0, -0.02436, 0.06036),
}
# fmt: on

# Göz çevresi (9 Aralık). Kalibre göz hedefleri, oturtmanın kendi yüzeyine ışın çarptırılarak bulunmuştu. Oturtma
# FLAME'in göz açıklığını gerçek gözün dışına koyunca döngü bu hatayı öğrenmişti. Şablonda alt kapak noktaları kapak
# kenarının 4,3–4,6 mm altında (kapak derisinde), dış köşe 3 mm içeride ve aşağıdaydı; 246 alt kapağa, iç köşe ve
# 173 göz ekseninin ~5 mm altına düşüyordu. Oturtma bu çerçeveyi fotoğrafa uydurunca modelde görünen küre
# fotoğraftaki gözden 5,1 mm dışa, 2,0 mm yukarı kayıyordu (Set B, göz açıklığı IoU 0,28). Fotoğrafın gözü kapak
# derisine boyanıyor, kürenin dış kısmı başka görünümlerden (çoğu video) doluyordu: gözde çift görüntü.
# Artık köşeler ve kapak noktaları FLAME'in gerçek açıklığının kenarındadır. Kapak noktalarının göz boyunca dağılımı
# (iç köşeden dış köşeye kesir) eski kalibrasyondan kalır; MediaPipe'ın kendi düzenidir, dikey hatadan etkilenmez.
EYE_UPPER_U: dict[int, float] = {173: 0.064, 158: 0.393, 159: 0.582, 246: 0.944}  # kişinin sağ gözü
EYE_LOWER_U: dict[int, float] = {153: 0.353, 145: 0.539}
EYE_INNER_MP, EYE_OUTER_MP = 133, 33
EYE_MIRROR_MP: dict[int, int] = {
    133: 362, 33: 263, 173: 398, 158: 385, 159: 386, 246: 466, 153: 380, 145: 374,
}
# FLAME'de görünen kürenin iç ucuyla göz köşesi arasında ~8 mm'lik, kapaklardan 1–2 mm gömük bir göl var; gerçek
# gözde gözyaşı eti ve plika ~4 mm. MediaPipe iç köşesi kürenin iç ucundan bu kadar içeriye konur: fotoğrafın
# sklerası küreye, gözyaşı eti göle düşer.
CARUNCLE_M = 0.004
LID_OFFSET_M = 0.0003  # hedef, görünen kürenin sınırından bu kadar dışarıda (kapağın üstünde)
EYE_GRID_M = 0.0001
EYEBALL_FIRST_VERTEX = 3931  # FLAME 2023: 3931–4476 sol, 4477–5022 sağ göz küresi
EYEBALL_RANGES = {"right": (4477, 5023), "left": (3931, 4477)}  # kişinin sağı −X


def _lid_margin_y(
    seen: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    x: float,
    upper: bool,
    x_med: float,
    y_med: float,
    side: float,
) -> float:
    """Kapak kenarının x'teki yüksekliği: kürenin göründüğü yerde sınırın LID_OFFSET_M dışı; kürenin iç ucundan
    1 mm dışa kadar olan iç kısımda (göl) o noktadaki kenardan iç köşeye (y_med) doğrusal."""

    def edge(col: int) -> float | None:
        rows = np.flatnonzero(seen[:, col])
        if not len(rows):
            return None
        return float(ys[rows.max()] + LID_OFFSET_M if upper else ys[rows.min()] - LID_OFFSET_M)

    x_b = x_med + side * 0.001  # iç uçtan 1 mm dışa: sınır burada güvenilir
    if side * (x - x_b) >= 0:
        y = edge(int(np.argmin(np.abs(xs - x))))
        if y is not None:
            return y
    y_b = edge(int(np.argmin(np.abs(xs - x_b))))
    if y_b is None:
        return float(y_med)
    x_in = x_med - side * CARUNCLE_M
    frac = float(np.clip((x - x_in) / (x_b - x_in), 0.0, 1.0))
    return float(y_med + frac * (y_b - y_med))


def flame_eye_contour_targets(v_template: np.ndarray | None = None) -> dict[int, np.ndarray]:
    """16 göz çevresi MediaPipe noktasının şablondaki yeri (metre): FLAME'in gerçek göz açıklığının kenarında.

    Açıklık, önden (−Z yönünde) ortografik bakışta görünen göz küresinin sınırıdır (0,1 mm ızgara). Dış köşe
    görünen kürenin dış ucunda, iç köşe iç ucundan CARUNCLE_M içeride, ikisi de uçtaki göz ekseni yüksekliğinde.
    Kapak noktaları iki köşe arasında kesirle (EYE_UPPER_U, EYE_LOWER_U) ve kürenin üst/alt sınırından LID_OFFSET_M
    dışarıda. Kürenin bitip gölün başladığı iç kısımda kapak yüksekliği köşeye doğru doğrusal iner. Hedef, o noktadan
    önden atılan ışının çarptığı yüzeydir (kapak ya da göl). Her göz kendi küresiyle ayrı bulunur (şablon tam
    simetrik değil: göz küresi merkezleri z'de 1,7 mm farklı)."""
    import open3d as o3d

    data = load_flame_data()
    v = np.asarray(data.v_template if v_template is None else v_template, dtype=np.float64)
    f = np.asarray(data.faces, dtype=np.int64)
    any_ball = (f >= EYEBALL_FIRST_VERTEX).all(axis=1)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    z0 = float(v[:, 2].max()) + 0.05

    def cast(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        o = np.column_stack([xy, np.full(len(xy), z0)])
        d = np.tile([0.0, 0.0, -1.0], (len(xy), 1))
        r = scene.cast_rays(o3d.core.Tensor(np.hstack([o, d]).astype(np.float32)))
        return r["t_hit"].numpy().astype(np.float64), r["primitive_ids"].numpy().astype(np.int64)

    out: dict[int, np.ndarray] = {}
    for eye, side in (("right", -1.0), ("left", 1.0)):
        lo, hi = EYEBALL_RANGES[eye]
        this_ball = ((f >= lo) & (f < hi)).all(axis=1)
        c = v[lo:hi].mean(axis=0)
        xs = np.arange(c[0] - 0.025, c[0] + 0.025, EYE_GRID_M)
        ys = np.arange(c[1] - 0.015, c[1] + 0.015, EYE_GRID_M)
        gx, gy = np.meshgrid(xs, ys)
        t, pid = cast(np.column_stack([gx.ravel(), gy.ravel()]))
        hit = np.isfinite(t)
        seen = np.zeros(t.shape, bool)
        seen[hit] = this_ball[pid[hit]]
        seen = seen.reshape(gx.shape)
        cols = np.flatnonzero(seen.any(axis=0))
        if len(cols) < 20:
            raise ValueError(f"FLAME şablonunda {eye} göz küresi önden görünmüyor")
        outward = side * xs[cols]  # + = şakağa doğru
        c_lat, c_med = cols[int(np.argmax(outward))], cols[int(np.argmin(outward))]
        x_lat, x_med = xs[c_lat], xs[c_med]
        y_lat, y_med = ys[seen[:, c_lat]].mean(), ys[seen[:, c_med]].mean()
        x_in, x_out = x_med - side * CARUNCLE_M, x_lat + side * LID_OFFSET_M
        names = {EYE_INNER_MP: (x_in, y_med), EYE_OUTER_MP: (x_out, y_lat)}
        for lid, upper in ((EYE_UPPER_U, True), (EYE_LOWER_U, False)):
            for mp, u in lid.items():
                x = x_in + u * (x_out - x_in)
                names[mp] = (x, _lid_margin_y(seen, xs, ys, x, upper, x_med, y_med, side))
        for mp, (x, y) in names.items():
            # Işın küreye çarparsa (sınırın hemen yanı) göz merkezinden dışa 0,1 mm adımlarla kapağa kayılır
            p = np.array([x, y])
            step = p - c[:2]
            step = step / max(float(np.linalg.norm(step)), 1e-9) * 0.0001
            for _ in range(30):
                th, pi = cast(p[None, :])
                if np.isfinite(th[0]) and not any_ball[pi[0]]:
                    break
                p = p + step
            else:
                raise ValueError(f"göz noktası {mp} kapağa oturtulamadı")
            key = mp if eye == "right" else EYE_MIRROR_MP[mp]
            out[key] = np.array([p[0], p[1], z0 - th[0]])
    return out


def is_oblique_observation(obs: Any) -> bool:
    """Gözlem çapraz/profil MediaPipe görünümü mü? (YOLO-pose kendi 18 noktasını kullanır, hariçtir)."""
    return (
        obs is not None
        and getattr(obs, "source", "mediapipe") == "mediapipe"
        and abs(float(getattr(obs, "yaw", 0.0))) > OBLIQUE_MIN_YAW
    )


@dataclass
class LandmarkEmbedding:
    """MediaPipe noktalarını FLAME üçgenleri üzerinde barycentric koordinatlarla temsil eder."""

    mp_indices: np.ndarray  # (K,) int64: MediaPipe 0..467 nokta indeksleri
    face_indices: np.ndarray  # (K,) int64: FLAME üçgen indeksleri (0..9975)
    bary_coords: np.ndarray  # (K, 3) float32: üçgen içi barycentric (u, v, w) ağırlıkları
    weights: np.ndarray  # (K,) float32: oturtma kaybı ağırlıkları (burun=3.0, göz/dudak=1.5, kontur=0.5)
    oblique_face_indices: np.ndarray | None = None
    oblique_bary_coords: np.ndarray | None = None

    def for_view(self, oblique: bool = False) -> "LandmarkEmbedding":
        """Görünüm sınıfına göre (ön ya da çapraz) tekil yüzey gömmesi döndürür."""
        if not oblique or self.oblique_face_indices is None or self.oblique_bary_coords is None:
            return self
        return LandmarkEmbedding(
            mp_indices=self.mp_indices,
            face_indices=self.oblique_face_indices,
            bary_coords=self.oblique_bary_coords,
            weights=self.weights,
        )

    def evaluate_numpy(self, vertices: np.ndarray, faces: np.ndarray, oblique: bool = False) -> np.ndarray:
        """(5023, 3) FLAME vertex dizisinden (K, 3) gömülü 3D noktaları hesaplar."""
        use_obl = oblique and self.oblique_face_indices is not None and self.oblique_bary_coords is not None
        f_idx = self.oblique_face_indices if use_obl else self.face_indices
        bary = self.oblique_bary_coords if use_obl else self.bary_coords
        tri_verts = vertices[faces[f_idx]]  # (K, 3, 3)
        return np.einsum("kij,ki->kj", tri_verts, bary)

    def evaluate_torch(self, vertices: Any, faces_tensor: Any, oblique: bool = False) -> Any:
        """Diferansiyellenebilir PyTorch: (B, 5023, 3) veya (5023, 3) -> (B, K, 3) veya (K, 3)."""
        import torch

        use_obl = oblique and self.oblique_face_indices is not None and self.oblique_bary_coords is not None
        raw_f = self.oblique_face_indices if use_obl else self.face_indices
        raw_b = self.oblique_bary_coords if use_obl else self.bary_coords
        f_idx = torch.as_tensor(raw_f, dtype=torch.long, device=vertices.device)
        bary = torch.as_tensor(raw_b, dtype=vertices.dtype, device=vertices.device)
        tri_v_idx = faces_tensor[f_idx]  # (K, 3)
        if vertices.ndim == 2:
            tri_verts = vertices[tri_v_idx]  # (K, 3, 3)
            return torch.einsum("kij,ki->kj", tri_verts, bary)
        tri_verts = vertices[:, tri_v_idx, :]  # (B, K, 3, 3)
        return torch.einsum("bkij,ki->bkj", tri_verts, bary)


# Şablona bağlı hesaplar bir kez yapılır (lru_cache). Önbellekten dönen nesneler paylaşılır: diziler salt
# okunurdur, sözlükler kopya olarak döner.


@lru_cache(maxsize=1)
def _outer_skin_vertex_mask() -> np.ndarray:
    """Göz küresi (eklem 3 ve 4) iç kürelerini dışlayıp yalnız dış yüz derisi vertex'lerini döndürür."""
    data = load_flame_data()
    eye_ball_w = data.weights[:, 3] + data.weights[:, 4]
    mask = eye_ball_w < 0.25
    mask.setflags(write=False)
    return mask


def compute_mirror_map(v_template: np.ndarray | None = None) -> list[int]:
    """FLAME 5023 topolojisi için sol-sağ simetri eşlemesini (-X <-> +X) hesaplar."""
    if v_template is None:
        return list(_template_mirror_map())
    return _mirror_map(v_template)


@lru_cache(maxsize=1)
def _template_mirror_map() -> tuple[int, ...]:
    return tuple(_mirror_map(load_flame_data().v_template))


def _mirror_map(v: np.ndarray) -> list[int]:
    from scipy.spatial import cKDTree

    mirrored = v.copy()
    mirrored[:, 0] *= -1.0
    tree = cKDTree(v)
    _, idxs = tree.query(mirrored, k=1)
    return [int(i) for i in idxs]


def find_anatomical_flame_vertices() -> dict[str, int]:
    """FLAME şablonu üzerinde Anıl'ın ölçüm/deformasyon motoru için 14 anatomik burun/yüz vertex'ini bulur."""
    return dict(_anatomical_flame_vertices())


@lru_cache(maxsize=1)
def _anatomical_flame_vertices() -> dict[str, int]:
    data = load_flame_data()
    v = data.v_template
    outer = _outer_skin_vertex_mask()
    mirror = compute_mirror_map()

    # Göz merkezleri (eklem 3: sol göz +X, eklem 4: sağ göz -X)
    j_init = data.j_regressor @ v
    eye_y = float(0.5 * (j_init[3, 1] + j_init[4, 1]))

    def pick(mask: np.ndarray, score: np.ndarray) -> int:
        cand = np.where(mask & outer)[0]
        if len(cand) == 0:
            cand = np.where(outer)[0]
        return int(cand[int(np.argmax(score[cand]))])

    mid = np.abs(v[:, 0]) < 0.0015
    # 1. Pronasale (burun ucu): ön orta hatta en ileri (+Z) nokta
    pronasale = pick(mid & (v[:, 1] > eye_y - 0.048) & (v[:, 1] < eye_y - 0.008) & (v[:, 2] > 0.06), v[:, 2])
    tip = v[pronasale]

    # 2. Nasion (burun kökü): göz hizası civarında tam orta hat (|x|<1.5mm) sırt eyer noktası
    nasion = pick(
        mid & (v[:, 1] >= eye_y - 0.003) & (v[:, 1] <= eye_y + 0.012) & (v[:, 2] > 0.053),
        -np.abs(v[:, 1] - (eye_y + 0.004)) + 0.2 * v[:, 2],
    )
    nas = v[nasion]

    # 3. Glabella: nasion'un ~14 mm üstünde alın-kaş arası orta nokta
    glabella = pick(
        mid & (v[:, 1] > nas[1] + 0.010) & (v[:, 1] < nas[1] + 0.024) & (v[:, 2] > 0.05),
        v[:, 2] - np.abs(v[:, 1] - (nas[1] + 0.015)),
    )

    # 4. Subnasale: burun ucu altında kolumella-üst dudak birleşim köşesi
    subnasale = pick(
        mid & (v[:, 1] < tip[1] - 0.009) & (v[:, 1] > tip[1] - 0.025) & (v[:, 2] > 0.055),
        -np.abs(v[:, 1] - (tip[1] - 0.0155)) + 0.5 * v[:, 2],
    )
    sub = v[subnasale]

    # 5. Rhinion ve Supratip: nasion -> pronasale sırt hattı üzerinde %45 ve %78 noktaları
    rhin_y = 0.55 * nas[1] + 0.45 * tip[1]
    rhinion = pick(mid & (np.abs(v[:, 1] - rhin_y) < 0.005) & (v[:, 2] > 0.055), v[:, 2])

    supra_y = 0.22 * nas[1] + 0.78 * tip[1]
    supratip = pick(mid & (np.abs(v[:, 1] - supra_y) < 0.0045) & (v[:, 2] > 0.06), v[:, 2])

    # 6. Kolumella noktası: pronasale ile subnasale ortası
    col_y = 0.5 * (tip[1] + sub[1])
    columella_point = pick(mid & (np.abs(v[:, 1] - col_y) < 0.005) & (v[:, 2] > sub[2]), v[:, 2])

    # 7. Labrale superius: subnasale'nin hemen altındaki üst dudak tepe noktası
    labrale_superius = pick(
        mid & (v[:, 1] < sub[1] - 0.005) & (v[:, 1] > sub[1] - 0.020) & (v[:, 2] > 0.055),
        v[:, 2],
    )

    # 8. Alare (sol +X, sağ simetri eşinden): burun kanadı en dış (+X) noktası
    alare_left = pick(
        (v[:, 0] > 0.011)
        & (v[:, 0] < 0.024)
        & (v[:, 1] > sub[1] - 0.003)
        & (v[:, 1] < tip[1] + 0.004)
        & (v[:, 2] > sub[2] - 0.006),
        v[:, 0] + 0.3 * v[:, 2],
    )
    alare_right = mirror[alare_left]
    al_l = v[alare_left]

    # 9. Alar crease (kanat-yanak oluğu) ve Subalare (kanat tabanı alt birleşimi)
    alar_crease_left = pick(
        (v[:, 0] > al_l[0] - 0.003)
        & (v[:, 0] < al_l[0] + 0.006)
        & (np.abs(v[:, 1] - al_l[1]) < 0.006)
        & (v[:, 2] < al_l[2] - 0.002)
        & (v[:, 2] > sub[2] - 0.014),
        -np.abs(v[:, 2] - (sub[2] - 0.006)),
    )
    alar_crease_right = mirror[alar_crease_left]

    subalare_left = pick(
        (v[:, 0] > 0.009)
        & (v[:, 0] < al_l[0] + 0.003)
        & (np.abs(v[:, 1] - sub[1]) < 0.0045)
        & (v[:, 2] > sub[2] - 0.009),
        -np.abs(v[:, 0] - (0.82 * al_l[0])),
    )
    subalare_right = mirror[subalare_left]

    return {
        "glabella": glabella,
        "nasion": nasion,
        "rhinion": rhinion,
        "supratip": supratip,
        "pronasale": pronasale,
        "columella_point": columella_point,
        "subnasale": subnasale,
        "labrale_superius": labrale_superius,
        "alare_left": alare_left,
        "alare_right": alare_right,
        "alar_crease_left": alar_crease_left,
        "alar_crease_right": alar_crease_right,
        "subalare_left": subalare_left,
        "subalare_right": subalare_right,
    }


# metadata.pivot anahtarları (docs/api.md): deformasyon motoru burun çerçevesini bunlardan kurar
PIVOT_LANDMARKS: tuple[str, ...] = ("nasion", "pronasale", "subnasale")


@lru_cache(maxsize=1)
def flame_pivot_indices() -> dict[str, int]:
    """Pivot noktalarının FLAME vertex indeksleri. Şablondan bir kez bulunur; topoloji sabit olduğu için
    her oturtulmuş mesh'te geçerlidir. Bölge önerisindeki (`shared/flame_regions.json`) landmark'larla aynıdır.
    """
    lms = find_anatomical_flame_vertices()
    return {name: lms[name] for name in PIVOT_LANDMARKS}


def flame_pivot(vertices: np.ndarray) -> dict[str, list[float]]:
    """FLAME mesh'inden metadata.pivot: {nasion, pronasale, subnasale} -> [x, y, z] metre.

    `vertices` (5023, 3) dışa aktarılan mesh'le aynı kanonik çerçevede olmalı. Burun ince ayarından
    (nose_refine) sonraki son vertex'lerle çağrılır; oturtmanın pivotu ince ayardan önceki burnu gösterir.
    FLAME topolojisi değilse ValueError: çağıran yer tutucu pivotuna düşer.
    """
    v = np.asarray(vertices)
    if v.shape != (FLAME_VERTEX_COUNT, 3):
        raise ValueError(f"FLAME vertex dizisi bekleniyordu ({FLAME_VERTEX_COUNT}, 3), gelen {v.shape}")
    return {name: [round(float(c), 5) for c in v[idx]] for name, idx in flame_pivot_indices().items()}


def build_nose_regions_proposal() -> dict[str, Any]:
    """shared/flame_regions.json şemasıyla birebir uyumlu burun alt bölgeleri + landmark + mirror_map önerisi."""
    return copy.deepcopy(_nose_regions_proposal())


@lru_cache(maxsize=1)
def _nose_regions_proposal() -> dict[str, Any]:
    data = load_flame_data()
    v = data.v_template
    outer = _outer_skin_vertex_mask()
    lms = find_anatomical_flame_vertices()
    mirror = compute_mirror_map()

    nas = v[lms["nasion"]]
    tip = v[lms["pronasale"]]
    sub = v[lms["subnasale"]]
    al_l = v[lms["alare_left"]]

    def region_list(mask: np.ndarray) -> list[int]:
        return [int(i) for i in np.where(mask & outer)[0]]

    def symmetrize(left_ids: list[int]) -> tuple[list[int], list[int]]:
        l_clean = sorted({i for i in left_ids if v[i, 0] >= -1e-4})
        r_clean = sorted({mirror[i] for i in l_clean if v[mirror[i], 0] <= 1e-4})
        return l_clean, r_clean

    nose_box = (
        (np.abs(v[:, 0]) <= al_l[0] + 0.009)
        & (v[:, 1] >= sub[1] - 0.005)
        & (v[:, 1] <= nas[1] + 0.008)
        & (v[:, 2] >= sub[2] - 0.012)
    )
    radix = nose_box & (np.abs(v[:, 0]) <= 0.011) & (v[:, 1] >= 0.70 * nas[1] + 0.30 * tip[1])
    dorsum = (
        nose_box
        & (np.abs(v[:, 0]) <= 0.010)
        & (v[:, 1] >= 0.25 * nas[1] + 0.75 * tip[1])
        & (v[:, 1] <= 0.80 * nas[1] + 0.20 * tip[1])
        & (v[:, 2] >= sub[2] - 0.002)
    )
    supratip = (
        nose_box
        & (np.abs(v[:, 0]) <= 0.010)
        & (v[:, 1] >= tip[1] + 0.003)
        & (v[:, 1] <= 0.35 * nas[1] + 0.65 * tip[1])
    )
    tip_lobule = nose_box & (np.abs(v[:, 0]) <= 0.011) & (np.linalg.norm(v - tip, axis=1) <= 0.013)
    columella = (
        nose_box & (np.abs(v[:, 0]) <= 0.0055) & (v[:, 1] >= sub[1] - 0.002) & (v[:, 1] <= tip[1] - 0.003)
    )

    alar_l_raw = region_list(
        nose_box & (v[:, 0] > 0.006) & (v[:, 1] >= sub[1] - 0.003) & (v[:, 1] <= tip[1] + 0.006)
    )
    alar_left, alar_right = symmetrize(alar_l_raw)

    alar_base_l_raw = region_list(
        nose_box
        & (v[:, 0] > 0.009)
        & (v[:, 1] >= sub[1] - 0.004)
        & (v[:, 1] <= sub[1] + 0.008)
        & (v[:, 2] <= tip[2] - 0.010)
    )
    alar_base_left, alar_base_right = symmetrize(alar_base_l_raw)

    sidewall_l_raw = region_list(
        nose_box
        & (v[:, 0] > 0.0045)
        & (v[:, 0] <= 0.016)
        & (v[:, 1] > tip[1] + 0.004)
        & (v[:, 1] < nas[1] + 0.002)
    )
    sidewall_left, sidewall_right = symmetrize(sidewall_l_raw)

    return {
        "schema_version": "0.1",
        "topology": f"FLAME 2023 ({FLAME_VERTEX_COUNT} vertex)",
        "status": "Ayhan tarafindan FLAME sablonu uzerinden otomatik uretildi (Anil RegionPicker ile ince ayarlayabilir)",
        "regions": {
            "nose_all": region_list(nose_box),
            "radix": region_list(radix),
            "dorsum": region_list(dorsum),
            "supratip": region_list(supratip),
            "tip_lobule": region_list(tip_lobule),
            "columella": region_list(columella),
            "alar_left": alar_left,
            "alar_right": alar_right,
            "alar_base_left": alar_base_left,
            "alar_base_right": alar_base_right,
            "sidewall_left": sidewall_left,
            "sidewall_right": sidewall_right,
        },
        "landmarks": lms,
        "mirror_map": mirror,
    }


@lru_cache(maxsize=1)
def _find_extra_flame_anchors() -> dict[int, np.ndarray]:
    """TPS hizalaması için MediaPipe nokta indeksi -> FLAME 3D koordinatı çapa eşlemesi."""
    data = load_flame_data()
    v = data.v_template
    outer = _outer_skin_vertex_mask()
    lms = find_anatomical_flame_vertices()
    j_init = data.j_regressor @ v  # 3: sol göz (+X), 4: sağ göz (-X)

    def nearest_outer(target_xyz: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        m = outer if mask is None else (outer & mask)
        cand = np.where(m)[0]
        d = np.linalg.norm(v[cand] - target_xyz[None, :], axis=1)
        return v[cand[int(np.argmin(d))]]

    # Sol göz (+X) kapak köşeleri (MP 362 iç, MP 263 dış) ve sağ göz (-X) simetrileri (MP 133 iç, MP 33 dış)
    eye_l = j_init[3]
    eye_inner_l = nearest_outer(eye_l + np.array([-0.013, 0.0, 0.012]), v[:, 0] > 0.008)
    eye_outer_l = nearest_outer(eye_l + np.array([0.015, 0.0, 0.006]), v[:, 0] > 0.032)
    eye_top_l = nearest_outer(eye_l + np.array([0.0, 0.006, 0.014]), v[:, 0] > 0.015)
    eye_bot_l = nearest_outer(eye_l + np.array([0.0, -0.006, 0.013]), v[:, 0] > 0.015)

    def mir_xyz(pt: np.ndarray) -> np.ndarray:
        return np.array([-pt[0], pt[1], pt[2]], dtype=np.float32)

    sub = v[lms["subnasale"]]
    # Ağız köşeleri ve alt dudak / çene
    mouth_l = nearest_outer(sub + np.array([0.024, -0.022, -0.008]), v[:, 0] > 0.018)
    lip_low = nearest_outer(sub + np.array([0.0, -0.029, 0.002]), np.abs(v[:, 0]) < 0.004)
    chin_candidates = np.where(
        outer & (np.abs(v[:, 0]) < 0.005) & (v[:, 1] < sub[1] - 0.042) & (v[:, 2] > 0.03)
    )[0]
    chin = v[chin_candidates[int(np.argmax(v[chin_candidates, 2] - 0.5 * v[chin_candidates, 1]))]]
    # Kulak önü / tragion (MP 234/454): eskiden z=+10 mm (yanak) alındığı için TPS tüm çene konturunu öne büküyordu
    cheek_l = nearest_outer(np.array([0.0728, 0.0020, -0.0254]), v[:, 0] > 0.055)

    anchors: dict[int, np.ndarray] = {
        9: v[lms["glabella"]],
        168: v[lms["nasion"]],
        6: v[lms["rhinion"]],
        195: v[lms["supratip"]],
        4: v[lms["pronasale"]],
        1: v[lms["columella_point"]],
        2: v[lms["subnasale"]],
        0: v[lms["labrale_superius"]],
        17: lip_low,
        152: chin,
        # Kanat noktaları gerçek yüzlerde ölçülen konuma göre (kalibrasyon): MP 98/327 kanat tabanı (subalare,
        # 1.2 mm), MP 129/358 kanat-yanak oluğu (5.6 mm). Eskiden 129/358 de alare'ye, yani 98/327 ile aynı
        # vertex'e düşüyordu (alar_flare_* anahtarı hiç yoktu).
        327: v[lms["subalare_left"]],
        98: v[lms["subalare_right"]],
        358: v[lms["alar_crease_left"]],
        129: v[lms["alar_crease_right"]],
        362: eye_inner_l,
        133: mir_xyz(eye_inner_l),
        263: eye_outer_l,
        33: mir_xyz(eye_outer_l),
        386: eye_top_l,
        159: mir_xyz(eye_top_l),
        374: eye_bot_l,
        145: mir_xyz(eye_bot_l),
        291: mouth_l,
        61: mir_xyz(mouth_l),
        454: cheek_l,
        234: mir_xyz(cheek_l),
    }
    return {k: np.asarray(val, dtype=np.float64) for k, val in anchors.items()}


def _canonical_mp_points_from_flame_render() -> np.ndarray | None:
    """FLAME şablonundan gölgeli sentetik ön görünüm çizip MediaPipe 478 kanonik 3D noktalarını alır."""
    import cv2

    from app.pipeline import landmarks

    data = load_flame_data()
    v = data.v_template
    f = data.faces
    outer = _outer_skin_vertex_mask()

    # Gölgeli yumuşak ten tonlu ön görünüm rasterizasyonu (kişisel veri içermez!)
    img_size = 512
    img = np.full((img_size, img_size, 3), 220, dtype=np.uint8)
    normals = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(normals, f[:, k], fn)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)

    # Ortografik izdüşüm: X -> sağ (+X şablonda ekran sağı), Y -> yukarı
    scale = 1850.0
    px = np.column_stack([img_size * 0.5 + v[:, 0] * scale, img_size * 0.52 - v[:, 1] * scale])

    # Z-sıralı ressam algoritmasıyla ön yüz üçgenlerini çiz
    tri_z = v[f, 2].mean(axis=1)
    front_tris = np.where((tri_z > -0.03) & outer[f].all(axis=1))[0]
    order = front_tris[np.argsort(tri_z[front_tris])]

    light_dir = np.array([0.15, 0.25, 0.95], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    for fi in order:
        tri = f[fi]
        pts2d = np.round(px[tri]).astype(np.int32)
        n_tri = normals[tri].mean(axis=0)
        if n_tri[2] < -0.1:
            continue
        shade = float(np.clip(0.35 + 0.65 * max(0.0, float(np.dot(n_tri, light_dir))), 0.2, 1.0))
        # Göz ve dudak bölgelerine hafif doğal kontrast ver ki MediaPipe kolayca kilitlensin
        c_xyz = v[tri].mean(axis=0)
        base_rgb = np.array([218.0, 178.0, 158.0])
        if abs(c_xyz[1] - 0.032) < 0.007 and 0.016 < abs(c_xyz[0]) < 0.045 and c_xyz[2] > 0.055:
            base_rgb = np.array([65.0, 52.0, 48.0])  # göz açıklığı kontrastı
        elif abs(c_xyz[1] + 0.028) < 0.008 and abs(c_xyz[0]) < 0.025 and c_xyz[2] > 0.065:
            base_rgb = np.array([185.0, 105.0, 105.0])  # dudak kontrastı
        color = tuple(int(np.clip(c * shade, 0, 255)) for c in base_rgb)
        cv2.fillConvexPoly(img, pts2d, color, lineType=cv2.LINE_AA)

    obs = landmarks.detect(img)
    if obs is None:
        return None
    # MediaPipe landmarks_3d: +X sağ (kişinin solu), +Y yukarı, +Z ileri -> FLAME ile aynı işaret!
    pts3d = obs.landmarks_3d.astype(np.float64)
    return pts3d


def project_targets_to_template_surface(targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """3D hedefleri (şablon çerçevesi, metre) şablonun dış deri üçgenlerine izdüşürür: (üçgen, barycentric)."""
    import trimesh.triangles as tri_ops
    from scipy.spatial import cKDTree

    data = load_flame_data()
    v = data.v_template.astype(np.float64)
    faces = data.faces
    outer = _outer_skin_vertex_mask()
    warped_targets = np.asarray(targets, dtype=np.float64).reshape(-1, 3)

    # Sadece dış yüz derisi üçgenlerine izdüşür (kulak önü z≈-25 mm dahil: z > -0.06)
    valid_face_mask = outer[faces].all(axis=1) & (v[faces, 2].mean(axis=1) > -0.06)
    valid_face_ids = np.where(valid_face_mask)[0]
    sub_faces = faces[valid_face_ids]
    sub_tris = v[sub_faces]  # (M, 3, 3)
    tri_centers = sub_tris.mean(axis=1)
    tree = cKDTree(tri_centers)
    _, cand_ids = tree.query(warped_targets, k=24)  # (K, 24)

    orig_face_indices = np.zeros(len(warped_targets), dtype=np.int64)
    closest_pts = np.zeros_like(warped_targets)
    for qi, pt in enumerate(warped_targets):
        c_tris = sub_tris[cand_ids[qi]]  # (24, 3, 3)
        c_pts = tri_ops.closest_point(c_tris, np.repeat(pt[None, :], len(c_tris), axis=0))
        dists = np.linalg.norm(c_pts - pt[None, :], axis=1)
        best_local = int(np.argmin(dists))
        orig_face_indices[qi] = valid_face_ids[cand_ids[qi, best_local]]
        closest_pts[qi] = c_pts[best_local]

    tri_vertices = v[faces[orig_face_indices]]  # (K, 3, 3)
    bary = tri_ops.points_to_barycentric(tri_vertices, closest_pts).astype(np.float32)
    bary = np.clip(bary, 0.0, 1.0)
    bary /= np.maximum(bary.sum(axis=1, keepdims=True), 1e-8)
    return orig_face_indices, bary


def embedding_from_targets(
    mp_indices: np.ndarray,
    targets: np.ndarray,
    oblique_targets: np.ndarray | None = None,
) -> LandmarkEmbedding:
    """Şablon çerçevesindeki hedef noktalardan gömme kurar (kalibrasyon betiği için)."""
    mp_arr = np.asarray(mp_indices, dtype=np.int64)
    face_idx, bary = project_targets_to_template_surface(targets)
    obl_face_idx: np.ndarray | None = None
    obl_bary: np.ndarray | None = None
    if oblique_targets is not None:
        obl_face_idx, obl_bary = project_targets_to_template_surface(oblique_targets)
    def _pt_weight(idx: int) -> float:
        if idx in NOSE_MP_SET:
            return 4.0
        if idx in EYE_MP_SET:
            return 2.5
        if idx in EAR_JAW_ANCHOR_MP_SET:
            return 1.8
        if idx in CONTOUR_MP_SET:
            return 0.8
        return 1.5

    weights = np.array([_pt_weight(idx) for idx in mp_arr.tolist()], dtype=np.float32)
    return LandmarkEmbedding(
        mp_indices=mp_arr,
        face_indices=face_idx,
        bary_coords=bary,
        weights=weights,
        oblique_face_indices=obl_face_idx,
        oblique_bary_coords=obl_bary,
    )


def embedding_tag() -> str:
    """Önbellek etiketi: üretim sürümü + kalibre hedeflerin özeti (hedefler değişince önbellek tazelenir)."""
    import hashlib

    payload = (
        sorted(CALIBRATED_TEMPLATE_TARGETS.items()),
        sorted(CALIBRATED_OBLIQUE_TARGETS.items()),
        (sorted(EYE_UPPER_U.items()), sorted(EYE_LOWER_U.items()), CARUNCLE_M, LID_OFFSET_M),
    )
    digest = hashlib.sha1(repr(payload).encode()).hexdigest()[:10]
    return f"v{EMBEDDING_VERSION}-{digest}"


def template_targets(calibrated: bool = True, oblique: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Gömülecek MediaPipe indeksleri ve şablon çerçevesindeki 3D hedefleri (metre).

    Hedefler sentetik FLAME çiziminde MediaPipe'ın bulduğu noktaların anatomik çapalara TPS ile bükülmesidir.
    `calibrated` ise CALIBRATED_TEMPLATE_TARGETS'taki noktalar gerçek yüzlerde ölçülen konumla, 16 göz çevresi
    noktası FLAME'in gerçek göz açıklığıyla (flame_eye_contour_targets) değiştirilir; `oblique` ise çapraz görünüm
    kolumella hedefleri (CALIBRATED_OBLIQUE_TARGETS) üzerine yazılır.
    """
    from scipy.interpolate import RBFInterpolator

    mp_canon = _canonical_mp_points_from_flame_render()
    anchors = _find_extra_flame_anchors()
    eye_targets = flame_eye_contour_targets() if calibrated else {}
    mp_idx_arr = np.array(FITTING_MP_INDICES, dtype=np.int64)
    if mp_canon is not None:
        anchor_keys = sorted(anchors.keys())
        src_pts = mp_canon[anchor_keys]
        dst_pts = np.stack([anchors[k] for k in anchor_keys], axis=0)
        rbf = RBFInterpolator(src_pts, dst_pts, kernel="thin_plate_spline", smoothing=1e-5)
        targets = rbf(mp_canon[mp_idx_arr])
    else:
        known = dict(anchors)
        if calibrated:
            known.update({k: np.asarray(val, dtype=np.float64) for k, val in CALIBRATED_TEMPLATE_TARGETS.items()})
            known.update(eye_targets)
        anchor_keys = [k for k in FITTING_MP_INDICES if k in known]
        mp_idx_arr = np.array(anchor_keys, dtype=np.int64)
        targets = np.stack([known[k] for k in anchor_keys], axis=0)
    if calibrated:
        for row, mp_i in enumerate(mp_idx_arr.tolist()):
            if mp_i in CALIBRATED_TEMPLATE_TARGETS:
                targets[row] = CALIBRATED_TEMPLATE_TARGETS[mp_i]
            if oblique and mp_i in CALIBRATED_OBLIQUE_TARGETS:
                targets[row] = CALIBRATED_OBLIQUE_TARGETS[mp_i]
            # göz çevresi her zaman gerçek açıklıktan (kalibrasyon çıktısında olsa da)
            if mp_i in eye_targets:
                targets[row] = eye_targets[mp_i]
    return mp_idx_arr, np.asarray(targets, dtype=np.float64)


def _build_and_save_embedding(out_npz: Path) -> LandmarkEmbedding:
    mp_idx_arr, targets = template_targets(calibrated=True, oblique=False)
    obl_targets = targets.copy()
    for row, mp_i in enumerate(mp_idx_arr.tolist()):
        if mp_i in CALIBRATED_OBLIQUE_TARGETS:
            obl_targets[row] = CALIBRATED_OBLIQUE_TARGETS[mp_i]
    emb = embedding_from_targets(mp_idx_arr, targets, oblique_targets=obl_targets)
    if len(emb.mp_indices) < len(FITTING_MP_INDICES):
        # Testlerde landmarks.detect sahtelendiyse eksik gömmeyi diske yazıp gerçek önbelleği bozma
        return emb
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        mp_indices=emb.mp_indices,
        face_indices=emb.face_indices,
        bary_coords=emb.bary_coords,
        oblique_face_indices=emb.oblique_face_indices,
        oblique_bary_coords=emb.oblique_bary_coords,
        weights=emb.weights,
        flame_source=np.array(load_flame_data().source_name),
        embedding_tag=np.array(embedding_tag()),
    )
    log.info("MediaPipe -> FLAME gömmesi üretildi (%d nokta): %s", len(emb.mp_indices), out_npz)
    return emb


@lru_cache(maxsize=1)
def load_mp_flame_embedding() -> LandmarkEmbedding:
    """Önbellekteki MediaPipe -> FLAME barycentric nokta gömmesini yükler (yoksa üretir)."""
    npz_path = get_settings().assets_dir / "precomputed" / "mp_to_flame_embedding.npz"
    need_build = not npz_path.is_file()
    if not need_build:
        # Gömme şablon geometrisinden üretilir: FLAME kaynağı ya da üretim sürümü değiştiyse yeniden üret.
        # Etiketsiz eski dosyalar generic_model.pkl ile üretilmişti.
        with np.load(npz_path, allow_pickle=False) as d:
            built_from = str(d["flame_source"]) if "flame_source" in d else LEGACY_EMBEDDING_SOURCE
            tag = str(d["embedding_tag"]) if "embedding_tag" in d else ""
        need_build = built_from != load_flame_data().source_name or tag != embedding_tag()
    if need_build:
        built = _build_and_save_embedding(npz_path)
        if built is not None and len(built.mp_indices) < len(FITTING_MP_INDICES):
            return built
    with np.load(npz_path, allow_pickle=False) as d:
        obl_f = d["oblique_face_indices"].astype(np.int64) if "oblique_face_indices" in d else None
        obl_b = d["oblique_bary_coords"].astype(np.float32) if "oblique_bary_coords" in d else None
        return LandmarkEmbedding(
            mp_indices=d["mp_indices"].astype(np.int64),
            face_indices=d["face_indices"].astype(np.int64),
            bary_coords=d["bary_coords"].astype(np.float32),
            weights=d["weights"].astype(np.float32),
            oblique_face_indices=obl_f,
            oblique_bary_coords=obl_b,
        )
