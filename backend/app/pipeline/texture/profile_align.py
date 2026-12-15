"""Kaba profil kamerasının yüzün ön konturuna hizalanması (doku ve bindirme için). Sahip: Eren.

MediaPipe ±90° profilde yüz bulamaz; oturtma bu görünümün kamerasını YOLO-pose'un burun çevresindeki 18 noktasından
kurar. Noktalar dar bir alanda toplandığı için kamera düzlem içinde birkaç derece dönük ve ~%8 ölçek hatalı
çıkıyordu (ölçüm: ön kontur farkı 13-20 px, 1600 px'lik görüntü). Kulak ve kulak arkası 45° fotoğraflardan
yalnız çok eğik açıyla görüldüğü için bu bölgeye cilt kayıyordu.

Hizalama: mesh'in ve kişi maskesinin yüz yönündeki ön konturu (alından çeneye, burun hariç) satır satır çıkarılır.
Mesh konturu fotoğraf konturuna ağırlıklı ICP ile 2B benzerlikle (ölçek, düzlem içi dönme, öteleme) oturtulur.
Benzerlik kameraya tam olarak yazılır: R' = Rz(θ)·R, t' = Rz(θ)·t, f' = s·f, c' = s·Rθ·c + τ. Burun satırları
dışarıda kalır: burun farkını ince ayar bulur, hizalamaya gömülmemeli.

Sınır: burunsuz kontur boyunca kayma (ölçek ↔ dikey öteleme) zayıf belirlidir; sentetik testte kontur ~1.5 px'e
oturur, noktalar konturda 4-8 px kayabilir. Bu yüzden profil dokuda yalnız 45°'nin göremediği yeri verir.
"""

import logging
from dataclasses import dataclass

import numpy as np

from app.pipeline.texture.projection import FLAME_HEAD_VERTEX_COUNT, Camera, project

log = logging.getLogger(__name__)

MASK_SCALE = 0.5  # ışın ve maske çözünürlüğü (tam görüntüye oran)
ICP_ITERS = 40
MAX_RESID_PX = (
    8.0  # hizalama sonrası ortalama kontur farkı (tam çözünürlük, px); üstündeyse kamera kullanılmaz
)
SCALE_RANGE = (0.85, 1.18)
MAX_ROTATION_DEG = 15.0
MIN_CONTOUR_ROWS = 40


@dataclass(frozen=True)
class ProfileRegistration:
    camera: Camera
    before_px: float  # hizalama öncesi ortalama kontur farkı
    after_px: float
    scale: float
    rotation_deg: float


def _render_mask(vertices: np.ndarray, faces: np.ndarray, cam: Camera, scale: float) -> np.ndarray:
    """Baş bileşeninin (göz küreleri hariç) kamera görüntüsündeki silüeti, scale çözünürlüğünde."""
    import open3d as o3d

    head = (
        (faces < FLAME_HEAD_VERTEX_COUNT).all(axis=1)
        if len(vertices) > FLAME_HEAD_VERTEX_COUNT
        else slice(None)
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces[head].astype(np.uint32))
    )
    w, h = max(1, int(cam.width * scale)), max(1, int(cam.height * scale))
    ys, xs = np.mgrid[0:h, 0:w]
    pix = np.stack(
        [(xs.ravel() + 0.5) / scale - 0.5, (ys.ravel() + 0.5) / scale - 0.5, np.ones(h * w)], axis=1
    )
    d = (pix @ np.linalg.inv(cam.K).T) @ cam.R
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rays = o3d.core.Tensor(np.hstack([np.broadcast_to(cam.center, d.shape), d]).astype(np.float32))
    return (scene.cast_rays(rays)["primitive_ids"].numpy() != scene.INVALID_ID).reshape(h, w)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    import cv2

    m = mask.astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 2:
        m = (lbl == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0


def _front_contour(mask: np.ndarray, face_right: bool) -> tuple[np.ndarray, np.ndarray]:
    """Satır başına yüz yönündeki en uç maske pikseli: (satırlar, x) maske ölçeğinde."""
    any_row = mask.any(axis=1)
    rows = np.flatnonzero(any_row)
    sub = mask[rows]
    if face_right:
        xs = sub.shape[1] - 1 - np.argmax(sub[:, ::-1], axis=1)
    else:
        xs = np.argmax(sub, axis=1)
    return rows.astype(np.float64), xs.astype(np.float64)


def _similarity(p: np.ndarray, q: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Ağırlıklı Umeyama: q ≈ s·R·p + t (2B)."""
    ws = w / max(float(w.sum()), 1e-12)
    pc, qc = (p * ws[:, None]).sum(0), (q * ws[:, None]).sum(0)
    pp, qq = p - pc, q - qc
    u, sv, vt = np.linalg.svd((pp * ws[:, None]).T @ qq)
    d = np.diag([1.0, float(np.sign(np.linalg.det(vt.T @ u.T)) or 1.0)])
    rot = vt.T @ d @ u.T
    var = float((ws * (pp**2).sum(1)).sum())
    s = float(np.trace(np.diag(sv) @ d) / max(var, 1e-12))
    return s, rot, qc - s * rot @ pc


def register_profile(
    vertices: np.ndarray,
    faces: np.ndarray,
    cam: Camera,
    person_mask: np.ndarray,
    anchors: dict[str, np.ndarray],
    below_chin: float = 0.10,
) -> ProfileRegistration | None:
    """Profil kamerasını ön kontura hizalar. anchors: glabella, nasion, subnasale, chin, pronasale (3B, metre).

    Modelin konturu glabellanın 0,30 açıklık üstünden çene ucunun below_chin açıklık altına dek alınır (açıklık:
    glabella–çene ucu satır farkı). Hizalama tutmazsa (kısa kontur, sınır dışı ölçek/dönme, büyük artık) None:
    çağıran görünümü kullanmaz."""
    from scipy.spatial import cKDTree

    if person_mask.shape != (cam.height, cam.width) or abs(cam.K[0, 0] - cam.K[1, 1]) > 1e-3 * cam.K[0, 0]:
        return None
    sc = MASK_SCALE
    mesh_m = _render_mask(vertices, faces, cam, sc)
    import cv2

    photo_m = _largest_component(
        cv2.resize(
            person_mask.astype(np.uint8), (mesh_m.shape[1], mesh_m.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    )
    names = ("glabella", "nasion", "subnasale", "chin", "pronasale")
    px, z = project(np.stack([anchors[n] for n in names]), cam)
    if (z <= 0).any():
        return None
    a = {n: (p + 0.5) * sc - 0.5 for n, p in zip(names, px, strict=True)}  # maske ölçeği
    center, _ = project(vertices[:FLAME_HEAD_VERTEX_COUNT].mean(axis=0, keepdims=True), cam)
    face_right = bool(px[4, 0] > center[0, 0])
    r_g, r_c = a["glabella"][1], a["chin"][1]
    span = r_c - r_g
    if span < 20:
        return None
    mr, mx = _front_contour(mesh_m, face_right)
    pr, pxs = _front_contour(photo_m, face_right)
    nose_lo, nose_hi = a["nasion"][1] - 0.05 * span, a["subnasale"][1] + 0.05 * span
    sel_m = (mr > r_g - 0.30 * span) & (mr < r_c + below_chin * span) & ~((mr > nose_lo) & (mr < nose_hi))
    sel_p = (pr > r_g - 0.60 * span) & (pr < r_c + 0.40 * span)
    if sel_m.sum() < MIN_CONTOUR_ROWS or sel_p.sum() < MIN_CONTOUR_ROWS:
        return None

    def full(xs: np.ndarray, rows: np.ndarray) -> np.ndarray:  # maske pikseli → tam çözünürlük piksel merkezi
        return np.stack([(xs + 0.5) / sc - 0.5, (rows + 0.5) / sc - 0.5], axis=1)

    p_pts, q_pts = full(mx[sel_m], mr[sel_m]), full(pxs[sel_p], pr[sel_p])
    tree = cKDTree(q_pts)
    before = float(tree.query(p_pts)[0].mean())
    s, rot, t = 1.0, np.eye(2), np.zeros(2)
    for _ in range(ICP_ITERS):
        d, nn = tree.query(s * p_pts @ rot.T + t)
        k = 1.345 * max(float(np.median(d)), 1.0)
        w = np.where(d <= k, 1.0, k / np.maximum(d, 1e-9))
        s, rot, t = _similarity(p_pts, q_pts[nn], w)
    after = float(tree.query(s * p_pts @ rot.T + t)[0].mean())
    theta = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
    if not (SCALE_RANGE[0] <= s <= SCALE_RANGE[1]) or abs(theta) > MAX_ROTATION_DEG or after > MAX_RESID_PX:
        log.warning(
            "profil hizası tutmadı (%s): ölçek %.3f, dönme %.1f°, kontur %.1f → %.1f px",
            cam.view,
            s,
            theta,
            before,
            after,
        )
        return None
    rz = np.eye(3)
    rz[:2, :2] = rot
    k_new = cam.K.copy()
    k_new[0, 0] *= s
    k_new[1, 1] *= s
    k_new[:2, 2] = s * rot @ cam.K[:2, 2] + t
    new_cam = Camera(cam.view, k_new, rz @ cam.R, rz @ cam.t, cam.width, cam.height)
    log.info(
        "profil hizalandı (%s): ölçek %.3f, dönme %+.1f°, kontur %.1f → %.1f px",
        cam.view,
        s,
        theta,
        before,
        after,
    )
    return ProfileRegistration(new_cam, before, after, s, theta)


def flame_profile_anchors(vertices: np.ndarray, faces: np.ndarray) -> dict[str, np.ndarray] | None:
    """FLAME'de hizalama noktaları (Ayhan'ın anatomik indeksleri ve MediaPipe gömmesi; ikisi de salt okunur)."""
    try:
        from app.pipeline.flame.embedding import find_anatomical_flame_vertices, load_mp_flame_embedding

        lms = find_anatomical_flame_vertices()
        emb = load_mp_flame_embedding()
        mp = list(np.asarray(emb.mp_indices))
        chin = emb.evaluate_numpy(vertices, faces)[mp.index(152)]  # MediaPipe 152: çene ucu
        return {
            "glabella": vertices[lms["glabella"]],
            "nasion": vertices[lms["nasion"]],
            "subnasale": vertices[lms["subnasale"]],
            "pronasale": vertices[lms["pronasale"]],
            "chin": np.asarray(chin, np.float64),
        }
    except Exception:
        log.exception("profil hizalama noktaları bulunamadı")
        return None
