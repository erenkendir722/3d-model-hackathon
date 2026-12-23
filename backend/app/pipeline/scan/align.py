"""Taramayı FLAME çerçevesine hizalama (Faz 2.6). Sahip: Eren.

1. Kayıtlı tarama karelerinde MediaPipe noktaları (SCAN_LM_EDGE'e küçültülmüş kopyada) bulunur; başın arkasında
   bulunan sahte yüzler atılır (true_faces).
2. Her nokta COLMAP kameralarıyla üçgenlenir: yalnız yaw'ı SCAN_LM_MAX_YAW içindeki kareler (profilde uzak
   taraftaki noktalar uydurulur), bozulması giderilmiş DLT. Yeniden izdüşüm hatası medyanın 3 katını ve
   SCAN_LM_OUTLIER_PX'i aşan görüşler atılıp yeniden çözülür.
3. Benzerlik dönüşümü (Umeyama): üçgenlenmiş noktalar → Yol 1 oturtmasındaki karşılıkları (MediaPipe→FLAME
   gömmesi). Kontur noktaları (gömme ağırlığı < 1) girmez: görüş açısıyla kayarlar. Aykırı noktalar (artık
   medyanın 3 katı) atılıp yeniden çözülür.
4. Ölçek iki yoldan: Procrustes ölçeği (Yol 1'in iris ölçeğini taşır) ve taramanın kendi iris çapı (11,7 mm).
   Fark raporlanır; dönüşüm Procrustes'inkidir.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.pipeline.scan.dense import ScanCamera

log = logging.getLogger(__name__)

SCAN_LM_EDGE = 1280
SCAN_LM_MAX_YAW = 40.0
SCAN_LM_MIN_VIEWS = 4
SCAN_LM_OUTLIER_PX = 6.0
# Karedeki yüzün dünyadaki yönü ortak yönden bundan çok sapıyorsa yüz sahtedir. İki taramada (Eren, Aralık 2026)
# gerçek yüzler en çok 27° saptı, kamera başın arkasındayken bulunan 6 sahte yüz 109–133°. Yukarıdan çekilen turda
# kameranın yüksekliği (en çok ~45°) da sapmaya girer: eğim hesaba katılmaz.
SCAN_FACE_MAX_OFFSET_DEG = 75.0
HUMAN_IRIS_DIAMETER_M = 0.0117
IRIS_RIGHT_H = (469, 471)  # kişinin sağ irisi: yatay halka uçları (MediaPipe 468–472)
IRIS_LEFT_H = (474, 476)
LANDMARKS_FILE = "landmarks3d.npz"  # iş klasöründe üçgenlenmiş yüz noktaları önbelleği


@dataclass
class Alignment:
    scale: float  # COLMAP birimi → metre
    R: np.ndarray  # (3, 3)
    t: np.ndarray  # (3,) metre; X_flame = scale · R · X_colmap + t
    residual_mm: float  # Procrustes artığı medyanı (kullanılan noktalar)
    used: int  # Procrustes'e giren nokta
    triangulated: int  # üçgenlenen nokta (≥ SCAN_LM_MIN_VIEWS görüş)
    reproj_px: float  # üçgenleme yeniden izdüşüm medyanı
    iris_scale: float | None  # taramanın iris çapından ölçek
    frames: int  # yüz bulunan kare

    def apply(self, pts: np.ndarray) -> np.ndarray:
        return self.scale * (np.asarray(pts, np.float64) @ self.R.T) + self.t


def frame_landmarks(images: Path, cams: list[ScanCamera]) -> dict[str, tuple[np.ndarray, float]]:
    """Kare adı → (478, 2) tam çözünürlükte nokta, yaw. Yüz bulunamayan kare yok."""
    import cv2

    from app.pipeline.io import _resize_long
    from app.pipeline.landmarks import detect

    out: dict[str, tuple[np.ndarray, float]] = {}
    for cam in cams:
        bgr = cv2.imread(str(images / cam.name), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        small = _resize_long(bgr, SCAN_LM_EDGE)
        try:
            obs = detect(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        except Exception:  # yüz noktası hatası: kare atlanır
            log.debug("tarama karesinde yüz noktası hatası: %s", cam.name, exc_info=True)
            obs = None
        if obs is None or obs.source != "mediapipe":
            continue
        scale = bgr.shape[1] / small.shape[1]
        out[cam.name] = (obs.landmarks_px.astype(np.float64) * scale, float(obs.yaw))
    return out


def true_faces(
    cams: list[ScanCamera], obs: dict[str, tuple[np.ndarray, float]]
) -> dict[str, tuple[np.ndarray, float]]:
    """frame_landmarks çıktısından sahte yüzleri ayıklar. Baş taramada sabittir: karedeki yüzün dünyadaki yönü her
    karede aynı olmalı. Kamera başın arkasındayken MediaPipe saçta yüz bulabiliyor; o yüz kameraya, yani ters yöne
    bakar. Ortak yön: öbür karelerin yönüne ortanca uzaklığı en küçük olan karenin yönü."""
    seen = [cam for cam in cams if cam.name in obs]
    if len(seen) < 3:
        return obs
    yaw = np.radians([obs[cam.name][1] for cam in seen])
    in_camera = np.stack([np.sin(yaw), np.zeros(len(yaw)), -np.cos(yaw)], axis=1)
    ahead = np.einsum("nji,nj->ni", np.stack([cam.R for cam in seen]), in_camera)
    angle = np.degrees(np.arccos(np.clip(ahead @ ahead.T, -1.0, 1.0)))
    keep = angle[int(np.argmin(np.median(angle, axis=1)))] <= SCAN_FACE_MAX_OFFSET_DEG
    if not keep.all():
        log.info("tarama: %d karede yüz sahte, atıldı", int((~keep).sum()))
    return {cam.name: obs[cam.name] for cam, ok in zip(seen, keep, strict=True) if ok}


def _dlt(norm: np.ndarray, cams: list[ScanCamera]) -> np.ndarray:
    """(V, 2) bozulması giderilmiş normalize koordinat ve kameralar → (3,) nokta (DLT, SVD)."""
    rows = []
    for (x, y), cam in zip(norm, cams, strict=True):
        P = np.hstack([cam.R, cam.t[:, None]])
        rows.append(x * P[2] - P[0])
        rows.append(y * P[2] - P[1])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    X = vt[-1]
    return X[:3] / X[3]


def _reproj(X: np.ndarray, px: np.ndarray, cams: list[ScanCamera]) -> np.ndarray:
    import cv2

    err = []
    for p, cam in zip(px, cams, strict=True):
        rvec, _ = cv2.Rodrigues(cam.R)
        q, _ = cv2.projectPoints(X[None, :], rvec, cam.t, cam.K, cam.dist)
        err.append(float(np.linalg.norm(q.reshape(2) - p)))
    return np.asarray(err)


def triangulate(
    cams: list[ScanCamera], obs: dict[str, tuple[np.ndarray, float]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(478, 3) nokta (bulunamayan NaN), (478,) yeniden izdüşüm medyanı (px), (478,) kullanılan görüş."""
    import cv2

    use = [
        (cam, obs[cam.name][0])
        for cam in cams
        if cam.name in obs and abs(obs[cam.name][1]) <= SCAN_LM_MAX_YAW
    ]
    n_lm = 478
    X = np.full((n_lm, 3), np.nan)
    err = np.full(n_lm, np.nan)
    views = np.zeros(n_lm, np.int64)
    if len(use) < SCAN_LM_MIN_VIEWS:
        return X, err, views
    norm = [cv2.undistortPoints(lm.reshape(-1, 1, 2), cam.K, cam.dist).reshape(-1, 2) for cam, lm in use]
    for j in range(n_lm):
        idx = list(range(len(use)))
        for _ in range(2):  # çöz, aykırı görüşleri at, yeniden çöz
            sub = [use[i][0] for i in idx]
            xj = _dlt(np.array([norm[i][j] for i in idx]), sub)
            e = _reproj(xj, np.array([use[i][1][j] for i in idx]), sub)
            keep = e <= max(3.0 * float(np.median(e)), SCAN_LM_OUTLIER_PX)
            if keep.all() or keep.sum() < SCAN_LM_MIN_VIEWS:
                break
            idx = [i for i, k in zip(idx, keep, strict=True) if k]
        if len(idx) >= SCAN_LM_MIN_VIEWS:
            X[j], err[j], views[j] = xj, float(np.median(e)), len(idx)
    return X, err, views


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """dst ≈ s · R · src + t (en küçük kareler, yansımasız)."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - mu_s, dst - mu_d
    cov = b.T @ a / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    R = u @ sign @ vt
    s = float(np.trace(np.diag(d) @ sign) / (a**2).sum(axis=1).mean())
    return s, R, mu_d - s * (R @ mu_s)


@dataclass
class ScanLandmarks:
    """Tarama karelerinde üçgenlenmiş MediaPipe noktaları (COLMAP çerçevesi). Ağır kısım (MediaPipe her karede);
    oturtmadan bağımsız olduğu için önbelleğe alınabilir (save / load)."""

    points: np.ndarray  # (478, 3), bulunamayan NaN
    reproj_px: np.ndarray  # (478,) yeniden izdüşüm medyanı
    views: np.ndarray  # (478,) kullanılan görüş
    frames: int  # yüz bulunan kare

    def save(self, path: Path) -> None:
        np.savez(path, points=self.points, reproj_px=self.reproj_px, views=self.views, frames=self.frames)

    @classmethod
    def load(cls, path: Path) -> ScanLandmarks:
        with np.load(path) as z:
            return cls(z["points"], z["reproj_px"], z["views"], int(z["frames"]))


def scan_landmarks(images: Path, cams: list[ScanCamera]) -> ScanLandmarks:
    obs = true_faces(cams, frame_landmarks(images, cams))
    X, err, views = triangulate(cams, obs)
    return ScanLandmarks(X, err, views, len(obs))


def scan_landmarks_cached(work: Path, cams: list[ScanCamera]) -> ScanLandmarks:
    """Üçgenlenmiş yüz noktaları; yoksa work/images'tan çıkarılıp LANDMARKS_FILE'a yazılır."""
    path = Path(work) / LANDMARKS_FILE
    if path.exists():
        return ScanLandmarks.load(path)
    lm = scan_landmarks(Path(work) / "images", cams)
    lm.save(path)
    return lm


def align_scan(
    images: Path, cams: list[ScanCamera], flame_vertices: np.ndarray, flame_faces: np.ndarray
) -> Alignment:
    """Taramanın COLMAP çerçevesi → FLAME (Yol 1 oturtması, metre). Yetersiz kanıtta RuntimeError."""
    return align_landmarks(scan_landmarks(images, cams), flame_vertices, flame_faces)


def align_landmarks(lm: ScanLandmarks, flame_vertices: np.ndarray, flame_faces: np.ndarray) -> Alignment:
    """Üçgenlenmiş noktalar → FLAME (Umeyama, aykırı ayıklamalı). Yetersiz kanıtta RuntimeError."""
    from app.pipeline.flame.embedding import load_mp_flame_embedding

    X, err = lm.points, lm.reproj_px
    emb = load_mp_flame_embedding()
    target = emb.evaluate_numpy(np.asarray(flame_vertices, np.float64), np.asarray(flame_faces))
    rigid = emb.weights >= 1.0
    mp = emb.mp_indices[rigid]
    dst = target[rigid]
    ok = np.isfinite(X[mp]).all(axis=1)
    src, dst = X[mp][ok], dst[ok]
    if len(src) < 10:
        raise RuntimeError(f"hizalama için üçgenlenen nokta az ({len(src)})")
    sel = np.ones(len(src), bool)
    for _ in range(3):
        s, R, t = umeyama(src[sel], dst[sel])
        res = np.linalg.norm(s * src @ R.T + t - dst, axis=1)
        new = res <= 3.0 * float(np.median(res[sel]))
        if (new == sel).all() or new.sum() < 10:
            break
        sel = new
    iris_scale = None
    d = [np.linalg.norm(X[a] - X[b]) for a, b in (IRIS_RIGHT_H, IRIS_LEFT_H) if np.isfinite(X[[a, b]]).all()]
    if d:
        iris_scale = HUMAN_IRIS_DIAMETER_M / float(np.mean(d))
    result = Alignment(
        scale=s,
        R=R,
        t=t,
        residual_mm=float(np.median(res[sel])) * 1000.0,
        used=int(sel.sum()),
        triangulated=int(np.isfinite(X).all(axis=1).sum()),
        reproj_px=float(np.nanmedian(err)),
        iris_scale=iris_scale,
        frames=lm.frames,
    )
    log.info(
        "tarama hizası: %d kare, %d nokta üçgenlendi (yeniden izdüşüm %.2f px), Procrustes %d nokta, artık %.2f mm, "
        "ölçek %.5f (iris %s)",
        result.frames,
        result.triangulated,
        result.reproj_px,
        result.used,
        result.residual_mm,
        result.scale,
        "yok" if iris_scale is None else f"{iris_scale:.5f}",
    )
    return result
