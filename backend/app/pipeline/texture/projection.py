"""Texel'lerin fotoğraflara izdüşümü, görünürlük, kişi maskesi ve bölge kilidi. Sahip: Eren.

Kamera OpenCV kuralı (docs/api.md): X_kamera = R · X_dünya + t; x sağ, y aşağı, z ileri.
ağırlık = görünürlük × kişi_maskesi × bölge_kilidi × max(0, n·v)^k × kenar sönümü
"""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from app.pipeline.parallel import rowwise

if TYPE_CHECKING:
    from app.pipeline.texture.projection_gpu import DeviceTexels

log = logging.getLogger(__name__)

NDOTV_POWER = 4  # yüzeye dik bakan görünüm baskın olsun
RAY_OFFSET_M = 2e-4  # kendi yüzeyine çarpmasın diye ışın başlangıcı normal yönünde 0,2 mm kaydırılır
EDGE_FADE_PX = 24  # görüntü kenarına yaklaşan izdüşümlerin ağırlığı sönümlenir
FLAME_VERTEX_COUNT = 5023
FLAME_HEAD_VERTEX_COUNT = 3931  # 0..3930 baş (+ kapak kıvrımları); 3931..4476 ve 4477..5022 göz küreleri
# Burun deliği iç cebi: ortam örtmesi (yarım kürede AO_MAX_DIST_M içinde mesh'e çarpan ışın oranı) bu aralıkta 0 → 1.
# FLAME şablonunda cep vertex'leri 0,6-0,95, dış burun/kanat/subnasale < 0,4 (AO ≥ 0,6: 91 vertex, AO ≥ 0,4: 107).
NOSTRIL_AO_RANGE = (0.45, 0.65)
AO_MAX_DIST_M = 0.012
AO_DIRS = 96
# MediaPipe göz konturu (kapak kenarı) indeksleri: kişinin sağ ve sol gözü
MP_EYE_CONTOURS = (
    (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
    (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466),
)
# Yan görünüm (kontura hizalanmış profil, profile_align.py) yalnız yanakların arkasında dokur: kulak, kulak arkası,
# yan saç. Yüzde 45° fotoğraflar MediaPipe ile hizalıdır; profil kamerası yalnız kontura oturur, yüze girmez.
SIDE_ZONE_X = (0.035, 0.020)  # |x| eşiği ve geçişi (m): yüz orta bölgesi dışarıda
SIDE_ZONE_Z = (0.035, 0.025)  # z bu değerin altına indikçe (yanak arkası) 0 → 1
EYE_MASK_MARGIN_PX = 1  # küre açıklığın 1 px içinden, kapak 1 px dışından örnekler (kirpik çizgisi iki yana da düşmesin)


def _smooth_box(val: np.ndarray, lo: float, hi: float, fade: float) -> np.ndarray:
    rise = np.clip((val - (lo - fade)) / max(fade, 1e-6), 0.0, 1.0)
    fall = np.clip(((hi + fade) - val) / max(fade, 1e-6), 0.0, 1.0)
    return (rise * fall).astype(np.float32)


def flame_front_lock(points: np.ndarray) -> np.ndarray:
    """PLAN.md §3 ön görünüm kilidi: göz/kapak/kaş, burun delikleri ve dudaklarda [0, 1] yumuşak maske."""
    ax = np.abs(points[:, 0])
    y, z = points[:, 1], points[:, 2]
    eyes_brows = _smooth_box(ax, 0.009, 0.048, 0.008) * _smooth_box(y, 0.007, 0.045, 0.007) * np.clip((z - 0.012) / 0.010, 0.0, 1.0)
    lips = _smooth_box(ax, 0.0, 0.028, 0.008) * _smooth_box(y, -0.056, -0.030, 0.006) * np.clip((z - 0.032) / 0.010, 0.0, 1.0)
    nostrils = _smooth_box(ax, 0.0, 0.014, 0.005) * _smooth_box(y, -0.025, -0.013, 0.004) * np.clip((z - 0.048) / 0.008, 0.0, 1.0)
    return np.maximum.reduce([eyes_brows, lips, nostrils]).astype(np.float32)


def flame_eye_region(points: np.ndarray) -> np.ndarray:
    """Göz/kapak kutusu (ön kilidin göz kısmı, kaşsız): açıklık maskesinin baş texel'lerine uygulandığı yer."""
    ax = np.abs(points[:, 0])
    y, z = points[:, 1], points[:, 2]
    return (_smooth_box(ax, 0.012, 0.048, 0.004) * _smooth_box(y, 0.010, 0.036, 0.004) * (z > 0.005)).astype(np.float32)


def side_zone(points: np.ndarray) -> np.ndarray:
    """(M,) [0, 1]: kanonik FLAME çerçevesinde yanak arkası (kulak, kulak arkası, yan saç, ense)."""
    ax = np.abs(points[:, 0])
    zx = np.clip((ax - SIDE_ZONE_X[0]) / SIDE_ZONE_X[1], 0.0, 1.0)
    zz = np.clip((SIDE_ZONE_Z[0] - points[:, 2]) / SIDE_ZONE_Z[1], 0.0, 1.0)
    return (zx * zz).astype(np.float32)


def _sphere_dirs(n: int) -> np.ndarray:
    """Fibonacci küresi: n eşit dağılmış birim yön (deterministik)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def flame_nostril_cavity(vertices: np.ndarray, normals: np.ndarray, vis: "Visibility") -> tuple[np.ndarray, np.ndarray]:
    """(V,) burun deliği iç cebi ağırlığı [0, 1] ve (V,) ortam örtmesi.

    Aday: baş bileşeninde burun altı kutusu (kanonik FLAME çerçevesi, metre). Karar normal yönüne değil
    geometriye dayanır: cep duvarından çıkan ışınların çoğu 12 mm içinde karşı duvara çarpar.
    """
    x, y, z = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    cand = np.flatnonzero(
        (np.arange(len(vertices)) < FLAME_HEAD_VERTEX_COUNT)
        & (np.abs(x) < 0.016)
        & (y > -0.030)
        & (y < 0.0)
        & (z > 0.040)
    )
    ao = np.zeros(len(vertices), np.float32)
    ao[cand] = vis.occlusion(vertices[cand].astype(np.float32), normals[cand].astype(np.float32))
    lo, hi = NOSTRIL_AO_RANGE
    weight = np.zeros(len(vertices), np.float32)
    weight[cand] = np.clip((ao[cand] - lo) / (hi - lo), 0.0, 1.0)
    return weight, ao


def eye_aperture_mask(landmarks_px: np.ndarray | None, valid: np.ndarray | None, width: int, height: int) -> np.ndarray | None:
    """MediaPipe göz konturlarından (H, W) uint8 açıklık maskesi; noktalar eksikse None."""
    if landmarks_px is None or len(landmarks_px) <= max(max(c) for c in MP_EYE_CONTOURS):
        return None
    import cv2

    mask = np.zeros((height, width), np.uint8)
    drawn = 0
    for contour in MP_EYE_CONTOURS:
        idx = np.asarray(contour)
        pts = np.asarray(landmarks_px, np.float64)[idx]
        if not np.isfinite(pts).all() or (valid is not None and not np.asarray(valid)[idx].all()):
            continue
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
        drawn += 1
    return mask if drawn else None


def flame_ear_region(points: np.ndarray) -> np.ndarray:
    """FLAME kulak kepçesi ve kulak önü geçiş bölgesi [0, 1]: çoklu açı hayalet izini önlemek için."""
    ax = np.abs(points[:, 0])
    y, z = points[:, 1], points[:, 2]
    return (
        np.clip((ax - 0.056) / 0.008, 0.0, 1.0)
        * _smooth_box(y, -0.046, 0.040, 0.008)
        * np.clip((0.016 - z) / 0.012, 0.0, 1.0)
    ).astype(np.float32)


TEXTURE_FG_PARTS = ("hair", "face_skin", "mp_face_skin", "body_skin", "nose", "eyebrow", "eye", "lip")
TEXTURE_FG_MIN_PX = 5000  # saç + deri bundan azsa segmentasyon kararsızdır: tüm kişi maskesi kullanılır


def texture_foreground(masks: Any) -> np.ndarray | None:
    """Dokuya girecek kişi pikselleri (H, W) bool: saç ve yüz/vücut derisi (+ YOLO yüz parçaları).

    Kıyafet (MediaPipe sınıf 4) ve aksesuar (5) dışarıda kalır: yoksa tişört FLAME boynuna boyanır. Saç ve
    derinin çevrelediği delikler (gözlük, küpe, göz) geri doldurulur; kenara değen kıyafet delik sayılmaz.
    """
    person = getattr(masks, "person", None)
    if person is None:
        return None
    keep = np.zeros(person.shape, bool)
    for name in TEXTURE_FG_PARTS:
        part = getattr(masks, name, None)
        if part is not None and part.shape == person.shape:
            keep |= part
    if int(keep.sum()) < TEXTURE_FG_MIN_PX:
        return person
    from scipy.ndimage import binary_fill_holes

    return binary_fill_holes(keep) & person


CLOTHES_NEAR_PX = 8  # kıyafete bu kadar yakın deri pikseli dokuya girmez (yaka gölgesi, maske kenarı)
CLOTHES_FADE_PX = 24  # sonraki bu kadar pikselde ağırlık 0 → 1


def clothes_fade(
    person: np.ndarray, keep: np.ndarray, near_px: float = CLOTHES_NEAR_PX, fade_px: float = CLOTHES_FADE_PX
) -> np.ndarray | None:
    """(H, W) [0, 1] çarpan: kıyafet (kişi ama doku ön planı değil) yakınındaki pikseller sönümlenir.

    Yakanın boyna düşen gölgesi ve 256 px'lik segmentasyonun kaba kenarı, boynun alt kısmına koyu mor şerit
    boyuyordu. Kıyafet yoksa None (çarpan gerekmez)."""
    clothes = person & ~keep
    if not clothes.any():
        return None
    import cv2

    dist = cv2.distanceTransform((~clothes).astype(np.uint8), cv2.DIST_L2, 3)
    return np.clip((dist - near_px) / max(fade_px, 1.0), 0.0, 1.0).astype(np.float32)


def foreground_mask_weight(person_mask: np.ndarray | None, erode_px: int = 5, feather_px: int = 12) -> np.ndarray | None:
    """Kişi maskesini kenardan aşındırıp yumuşatarak arka plan duvar sızıntısını sıfırlar."""
    if person_mask is None:
        return None
    m_u8 = person_mask.astype(np.uint8)
    if int(m_u8.sum()) < 500:  # sentetik/boş test görüntüsü: maskeleme yapma
        return None
    import cv2

    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m_u8 = cv2.erode(m_u8, k)
    if int(m_u8.sum()) < 200:
        return None
    dist = cv2.distanceTransform(m_u8, cv2.DIST_L2, 3)
    return np.clip(dist / max(float(feather_px), 1.0), 0.0, 1.0).astype(np.float32)


@dataclass
class Camera:
    view: str
    K: np.ndarray  # (3, 3)
    R: np.ndarray  # (3, 3)
    t: np.ndarray  # (3,)
    width: int
    height: int

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Camera":
        return cls(
            view=d["view"],
            K=np.asarray(d["K"], np.float64),
            R=np.asarray(d["R"], np.float64),
            t=np.asarray(d["t"], np.float64).reshape(3),
            width=int(d["width"]),
            height=int(d["height"]),
        )

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t


def texel_surface(
    vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, tri_id: np.ndarray, bary: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Texel'lerin 3D noktası ve (yumuşak) normali."""

    def rows(tri: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        corners = faces[tri]  # (M, 3)
        points = np.einsum("mk,mkd->md", weight, vertices[corners])
        n = np.einsum("mk,mkd->md", weight, normals[corners])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        return points.astype(np.float32), n.astype(np.float32)

    return rowwise(rows, tri_id, bary)


def project(points: np.ndarray, cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    cam_pts = points.astype(np.float64) @ cam.R.T + cam.t
    z = cam_pts[:, 2]
    uvw = cam_pts @ cam.K.T
    px = uvw[:, :2] / np.where(np.abs(uvw[:, 2:3]) < 1e-9, 1e-9, uvw[:, 2:3])
    return px.astype(np.float32), z


class Visibility:
    """Open3D RaycastingScene (CPU, Embree). Mesh başına bir kez kurulur, her görünümde kullanılır."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        import open3d as o3d

        self._o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(
            o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32))
        )

    def cast(self, rays: np.ndarray) -> np.ndarray:
        """(K, 6) ışın (başlangıç, birim yön) → (K,) ilk isabet uzaklığı; isabet yoksa inf."""
        return self.scene.cast_rays(self._o3d.core.Tensor(np.ascontiguousarray(rays, np.float32)))["t_hit"].numpy()

    def intersect(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(K, 6) ışın → (K,) isabet uzaklığı (yoksa inf), (K,) üçgen indeksi, (K, 2) üçgen içi (u, v):
        barycentric ağırlıklar (1 − u − v, u, v)."""
        ans = self.scene.cast_rays(self._o3d.core.Tensor(np.ascontiguousarray(rays, np.float32)))
        prim = ans["primitive_ids"].numpy().astype(np.int64)
        return ans["t_hit"].numpy(), prim, ans["primitive_uvs"].numpy().astype(np.float64)

    def visible(self, points: np.ndarray, normals: np.ndarray, cam_center: np.ndarray) -> np.ndarray:
        to_cam = cam_center[None, :].astype(np.float32) - points
        dist = np.linalg.norm(to_cam, axis=1)
        dirs = to_cam / np.maximum(dist[:, None], 1e-9)
        origins = points + normals * RAY_OFFSET_M
        t_hit = self.cast(np.hstack([origins, dirs]))
        return t_hit >= dist - RAY_OFFSET_M

    def occlusion(
        self, points: np.ndarray, normals: np.ndarray, max_dist: float = AO_MAX_DIST_M, n_dirs: int = AO_DIRS
    ) -> np.ndarray:
        """(N,) ortam örtmesi: normal yarım küresindeki ışınların max_dist içinde mesh'e çarpan oranı."""
        if len(points) == 0:
            return np.zeros(0, np.float32)
        dirs = _sphere_dirs(n_dirs).astype(np.float32)
        side = np.sign(normals @ dirs.T)  # (N, D): yarım küreye çevir
        side[side == 0] = 1.0
        d = dirs[None, :, :] * side[..., None]
        o = np.repeat((points + normals * RAY_OFFSET_M)[:, None, :], n_dirs, axis=1)
        rays = self._o3d.core.Tensor(np.concatenate([o, d], axis=2).reshape(-1, 6).astype(np.float32))
        t_hit = self.scene.cast_rays(rays)["t_hit"].numpy().reshape(len(points), n_dirs)
        return (t_hit < max_dist).mean(axis=1).astype(np.float32)


def view_weights(
    points: np.ndarray,
    normals: np.ndarray,
    cam: Camera,
    vis: Visibility,
    fg_weight: np.ndarray | None = None,
    front_lock: np.ndarray | None = None,
    ear_mask: np.ndarray | None = None,
    device_texels: "DeviceTexels | None" = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(M,) ağırlık ve (M, 2) piksel konumu. Arkası dönük, kadraj dışı ve arka plan texel'ler 0 alır.

    device_texels: aynı points, normals, front_lock ve ear_mask ile GPU'da kurulmuş texel'ler
    (projection_gpu.DeviceTexels). Verilirse hesap GPU'da yapılır; GPU hata verirse uyarıyla CPU'da yeniden."""
    if device_texels is not None:
        from app.pipeline.texture.projection_gpu import view_weights_torch

        try:
            return view_weights_torch(device_texels, cam, vis, fg_weight)
        except Exception:  # GPU belleği, sürücü: aynı sonuç CPU'da
            log.warning("görünüm ağırlığı GPU'da hesaplanamadı (%s); CPU'da yeniden", cam.view, exc_info=True)
    px, z = project(points, cam)
    view_dir = cam.center[None, :] - points
    view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-12)
    ndotv = np.einsum("ij,ij->i", normals, view_dir)

    w = np.zeros(len(points), np.float32)
    margin = np.minimum.reduce([px[:, 0], px[:, 1], cam.width - 1 - px[:, 0], cam.height - 1 - px[:, 1]])
    candidate = (ndotv > 0.05) & (z > 0) & (margin > 0)
    if not candidate.any():
        return w, px
    idx = np.flatnonzero(candidate)
    seen = vis.visible(points[idx], normals[idx], cam.center)
    idx = idx[seen]
    if len(idx) == 0:
        return w, px
    fade = np.clip(margin[idx] / EDGE_FADE_PX, 0, 1)
    wt = (ndotv[idx] ** NDOTV_POWER) * fade

    if fg_weight is not None and fg_weight.shape == (cam.height, cam.width):
        xi = np.clip(np.round(px[idx, 0]).astype(np.int32), 0, cam.width - 1)
        yi = np.clip(np.round(px[idx, 1]).astype(np.int32), 0, cam.height - 1)
        wt = wt * fg_weight[yi, xi]

    if front_lock is not None:
        fl = front_lock[idx]
        if cam.view == "front":
            wt = wt * (1.0 + 5.0 * fl)
        else:
            wt = wt * (1.0 - 0.96 * fl)

    if ear_mask is not None and cam.view.startswith("video_"):
        # Kulak kıvrımlarında net fotoğraf görünümü video karesine baskın olsun
        wt = wt * (1.0 - 0.85 * ear_mask[idx])

    w[idx] = wt
    return w, px
