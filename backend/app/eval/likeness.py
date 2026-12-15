"""Set B'de benzerlik ölçümü: kamera fotoğraftan, model akıştan. Sahip: Eren.

docs/benzerlik_plani.md §2.2 ve Faz 0.5. Her Set B fotoğrafı için:

1. Yüz noktaları bulunur: MediaPipe, ±90°'de YOLO-pose yedeği (akışla aynı: landmarks.detect_with_fallback).
2. Kamera fotoğraftan kurulur. Odak EXIF'ten gelir (akışın varsayımı), poz PnP ile modelin kendi gömülü
   noktalarına bulunur. PnP burnun şekil noktalarını kullanmaz (göz, dudak, çene ucu, glabella, nasion, subnasale):
   burun hatası kameraya emilmesin. ±90° profilde YOLO-pose'un yakın taraf noktalarıyla PnP yapılır, ardından
   kamera burunsuz ön kontura 2B hizalanır (texture/profile_align.register_profile). Ölçülen burun bandı hizaya
   girmez. Profil biçimi (tanı; eval/profile.py) kendi hizasıyla ölçülür: çene altı ve giysi de girmez.
3. Model bu kameradan çizilir (render.py) ve fotoğrafla karşılaştırılır.
4. Bir açının birden çok karesi varsa (`<açı>_2`, `<açı>_3` …) her kare kendi kamerasıyla ölçülür; açının sayıları
   karelerin ortalamasıdır (merge_frames).

Akışın kameraları (metadata.cameras) kullanılmaz: akış kendi kendini notlamaz. Set B hiçbir zaman girdi olmaz.
Çıktı yalnız sayıdır: hata, oran, sayım ve kamera açısı. Kişinin yüzünün mutlak ölçüleri yazılmaz.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from app.eval import metrics
from app.eval.glb import EvalModel, ModelError
from app.eval.render import Render, Renderer
from app.pipeline.texture.projection import FLAME_HEAD_VERTEX_COUNT, MP_EYE_CONTOURS, Camera, project

log = logging.getLogger(__name__)

# Set B dosya adları (§3): Set A'nın beş açısı + alttan ve ~30° yukarıdan çekim
SETB_VIEWS = ("front", "right45", "left45", "right90", "left90", "below", "above")
PROFILE_VIEWS = ("right90", "left90")
NOSE_BASE_VIEWS = ("front", "below")  # burun genişliği ve kanat konumu (A4)
RIDGE_VIEWS = ("front", "above")  # burun sırtının yanal sapması (A4, A5)
REGIONS = ("alin", "yanak", "burun", "dudak", "goz_cevresi", "kulak", "boyun")
SHARPNESS_REGIONS = ("alin", "yanak", "burun", "dudak", "goz_cevresi")

LIP_MP = (61, 291, 0, 17, 13, 14, 37, 267, 40, 270, 84, 314, 78, 308)
PNP_EXTRA_MP = (152, 9, 168, 2)  # çene ucu, glabella, nasion, subnasale: burun şekli değil, kök ve taban
RIDGE_MP = (168, 6, 197, 195, 5, 4)  # nasion → burun ucu
ALAR_MP = (
    98,
    327,
    129,
    358,
)  # kanat tabanları ve kanatların en geniş noktası (landmarks.MP_LANDMARK_INDICES)
WIDTH_MP = (129, 358)
# Kapak orta noktaları (üst, alt): kişinin sağ ve sol gözü. Açıklık bu iki çiftin ortalamaları arasıdır (1.1)
EYE_LID_MP = (((159, 158), (145, 153)), ((386, 385), (374, 380)))
# Göz açıklığı örtüşmesi (gömmeden bağımsız): MediaPipe göz konturu ↔ o gözün FLAME küresi (vertex aralığı) ve
# dışa bakış yönü (x işareti). Kişinin sağ gözü −X'te, küresi 4477–5022.
EYE_OPENING = ((MP_EYE_CONTOURS[0], (4477, 5023), -1.0), (MP_EYE_CONTOURS[1], (3931, 4477), 1.0))
EYE_OUTWARD_DEG = 15.0  # gözün baktığı yön kanonik +Z'den bu kadar dışa (fitting/eyelids.py ile aynı)
EYE_OPENING_MIN_FACING = 0.6  # bu yönle kameraya yön arasındaki cos; altında göz sayılmaz (çaprazda uzak göz)
EYE_OPENING_MIN_PX = 50
# Burun delikleri (1.6, A4): önden ve alttan, modelin geometrik burun deliği cebinin çevresinde koyu delik maskesi.
NOSTRIL_VIEWS = ("front", "below")
NOSTRIL_MARGIN_MM = 3.0  # arama bölgesi: çizimde görünen cep + bu kadar
NOSTRIL_MIN_BLOB_MM2 = 3.0  # bundan küçük koyu leke delik sayılmaz
NOSE_BASE_PARTS = ("tip_lobule", "columella", "alar_left", "alar_right", "alar_base_left", "alar_base_right")

# Profil biçiminin (eval/profile.py) çene penceresi için modelin alt dudak noktası (MediaPipe gömmesi)
PROFILE_SHAPE_MP = {"lower_lip": (17,)}
# Profil biçimi farkları (model − foto; eval/profile.py), işaretli: çene burun ucuna göre (+ = model önde), burun
# bölümleri fotoğraf silüetine göre (+ = model dışarıda). Tanı, hedefsiz. Burun bölümleri gözle doğrulanmadı: v1.1'in
# burnunu basık ölçüyor, Eren kilde iyi buldu (15 Aralık).
PROFILE_SHAPE_KEYS = (
    "profile_chin_signed_mm",
    "profile_chin_angle_signed_deg",
    "profile_nose_root_signed_mm",
    "profile_nose_dorsum_signed_mm",
    "profile_nose_tip_signed_mm",
    "profile_nose_columella_signed_mm",
)
# Profil biçiminin hizasında (profile_shape_errors) modelin konturu çene ucunun bu kadar üstünde biter
# (glabella–çene açıklığının oranı). Ana ölçülerin hizası akışın varsayılanında kalır (0,10 alta). Çene altında yaka,
# boyun ya da giysi kareden kareye değişir: Set B'de aynı pozun üç karesinde ana hizanın ölçeği 0,99 ile 1,08
# arasında oynuyor, burun konturu da onu izliyor (aynı pozda 0,8–2,2 mm). Çene altı çıkınca v1.1'in ölçeği altı karede
# 0,98–1,00. Ana ölçüye alınmadı: v1.1'in burun konturu 1,23 → 2,30 mm oluyor, Eren kilde burnu iyi buldu (15 Aralık).
PROFILE_SHAPE_BELOW_CHIN = -0.05

MIN_PNP_POINTS = 6
# YOLO-pose'un (profil) 18 noktasının çoğu burunda. PnP yalnız burun dışı yakın taraf noktalarını kullanır: burun
# noktaları girerse burun hatası kameraya emilir ve kontur hizası bunu geri alamaz (kontur boyunca kayabilir).
PROFILE_ANCHOR_MP = (
    168,
    2,
    33,
    263,
    61,
    291,
    152,
)  # nasion, subnasale, göz dış köşesi, ağız köşesi, çene ucu
MIN_PROFILE_ANCHORS = 5
BACKFACE_DOT = -0.15  # multiview_fit._solve_view_pnp ile aynı
OCCLUSION_TOL_M = 0.003  # yüz noktası çizimdeki derinlikten bu kadar gerideyse görünmez sayılır
MIN_REGION_PX = 200
COLOR_BLUR_SIGMA_PX = 1.5  # gözenek ölçeği ve alt piksel hizası renk farkına girmesin
# Göreli renk farkı: görünüm başına tek kanal kazancı (doğrusal RGB: pozlama ve beyaz dengesi) modelden fotoğrafa
# uydurulur, kalan fark bölge bölge ölçülür. Set A ile Set B ayrı oturumlarda çekildi; telefonun otomatik
# pozlaması yüzü oturuma ve arka plana göre birkaç L* farklı tutuyor. Mutlak ΔE bu farkı da ölçer, göreli ΔE
# yalnız dokunun bölgeler arası tutarlılığını (leke, dikiş, yanlış bölge rengi).
COLOR_GAIN_RANGE = (0.5, 2.0)
EDGE_MARGIN_PX = 4  # silüet kenarı (çizimin boş arka planı) ölçüme girmez

# §2.2 son hedefleri: docs/benzerlik_plani.md ile aynı tutulur (8 Aralık'ta başlangıç ölçümüne göre güncellendi).
# Faz ara hedefleri planın çıkış kapılarındadır.
TARGETS: dict[str, tuple[str, float]] = {
    "profile_contour_mm": ("<=", 1.0),
    "profile_iou": (">=", 0.93),
    "nose_width_mm": ("<=", 0.5),
    "alar_position_mm": ("<=", 0.5),
    "color_de2000_median": ("<=", 3.0),
    "sharpness_ratio": (">=", 0.9),
    "landmark_mm": ("<=", 1.5),
    "ridge_lateral_mm": ("<=", 0.5),
    "defects_total": ("<=", 0.0),
}


# ---------------------------------------------------------------- girdiler


def find_setb(folder: Path) -> dict[str, list[Path]]:
    """Set B klasöründe görünüm adı → kareler (uzantı serbest, büyük/küçük harf duyarsız).

    Bir açının ek kareleri `<görünüm>_2`, `<görünüm>_3` … adıyla durur. Görünümün sayıları karelerin
    ortalamasıdır (evaluate): tek karede profil konturu kareden kareye ~0,4 mm oynuyordu (9 Aralık).
    Önce `<görünüm>` gelir, ekler numara sırasıyla."""
    from app.pipeline.io import IMAGE_SUFFIXES

    found: dict[str, dict[int, Path]] = {}
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        slot, _, num = path.stem.lower().partition("_")
        index = 1 if not num else (int(num) if num.isdigit() and int(num) >= 2 else None)
        if slot in SETB_VIEWS and index is not None:
            found.setdefault(slot, {}).setdefault(index, path)
    return {slot: [frames[i] for i in sorted(frames)] for slot, frames in found.items()}


FRAME_SPREAD_KEYS = (
    "profile_contour_mm",
    "profile_contour_signed_mm",
    "profile_iou",
    "landmark_mm",
    "eye_aperture_signed_mm",
    "eye_opening_iou",
    "nostril_iou",
    "nose_width_mm",
    "alar_position_mm",
    "sharpness_ratio",
    *PROFILE_SHAPE_KEYS,
)


def merge_frames(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Bir açının kare sonuçlarını birleştirir: sayılar ortalanır (sayımlar yuvarlanır), sözlükler anahtar
    anahtar birleşir, metin ilk karedendir, evet/hayır herhangi bir karede evetse evettir. Yalnız ölçülebilen
    kareler girer; hiçbiri ölçülemediyse ilk karenin durumu döner. `frames`: birleşen kare sayısı;
    `frame_values`: ana ölçülerin kare kare değerleri (yayılım için)."""
    ok = [r for r in results if r.get("status") == "ok"]
    if not ok:
        return dict(results[0]) if results else {"status": "missing"}

    def merge(values: list[Any]) -> Any:
        present = [v for v in values if v is not None]
        if not present:
            return None
        if all(isinstance(v, bool) for v in present):
            return any(present)
        if all(isinstance(v, int | float) and not isinstance(v, bool) for v in present):
            mean = float(np.mean(present))
            return round(mean) if all(isinstance(v, int) for v in present) else mean
        if all(isinstance(v, dict) for v in present):
            keys = list(dict.fromkeys(k for v in present for k in v))
            return {k: merge([v.get(k) for v in present]) for k in keys}
        return present[0]

    out = merge(ok)
    # Yüz noktası ölçüleri kaynağa bağlı (MediaPipe ile YOLO-pose noktaları aynı tanımda değil): yalnız ilk
    # karenin kaynağındaki kareler ortalanır
    same = [r for r in ok if r.get("landmark_source") == ok[0].get("landmark_source")]
    for key in [k for k in out if k.startswith("landmark")]:
        out[key] = merge([r.get(key) for r in same])
    out["frames"] = len(ok)
    if len(ok) > 1:
        out["frame_values"] = {k: [r.get(k) for r in ok] for k in FRAME_SPREAD_KEYS if k in out}
    return out


@lru_cache(maxsize=1)
def flame_region_labels() -> np.ndarray:
    """(5023,) FLAME vertex'i → REGIONS indeksi (-1: bölge dışı). Şablon çerçevesinde kutular:
    scripts/arsiv/photo_consistency.py (6 Aralık) ile aynı; burun shared/flame_regions.json → nose_all,
    kulak texture/projection.flame_ear_region. Çene §2.2 listesinde yok, göz küreleri deri değil."""
    from app.config import REPO_ROOT
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.texture.projection import flame_ear_region

    p = load_flame_data().v_template.astype(np.float64)
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    labels = np.full(len(p), -1, np.int64)

    def put(name: str, where: Any) -> None:
        labels[where] = REGIONS.index(name)

    put("boyun", y < -0.07)
    put("alin", (y > 0.05) & (z > 0.0))
    put("kulak", flame_ear_region(p) > 0.5)
    put("yanak", (x > 0.02) & (x <= 0.065) & (y > -0.06) & (y < 0.012) & (z > 0.0))
    put("goz_cevresi", (x > 0.009) & (x <= 0.05) & (y >= 0.008) & (y <= 0.045) & (z > 0.015))
    shared = json.loads((REPO_ROOT / "shared" / "flame_regions.json").read_text(encoding="utf-8"))
    put("burun", np.asarray(shared["regions"]["nose_all"], np.int64))
    put("dudak", (x < 0.03) & (y >= -0.058) & (y <= -0.028) & (z > 0.03))
    labels[(x < 0.035) & (y < -0.058) & (y >= -0.09) & (z > 0.02)] = -1  # çene
    labels[FLAME_HEAD_VERTEX_COUNT:] = -1  # göz küreleri
    labels.setflags(write=False)
    return labels


@lru_cache(maxsize=1)
def nose_base_vertices() -> np.ndarray:
    """Burun tabanı vertex'leri (shared/flame_regions.json): uç, kolumella, kanatlar ve kanat tabanları."""
    from app.config import REPO_ROOT

    regions = json.loads((REPO_ROOT / "shared" / "flame_regions.json").read_text(encoding="utf-8"))["regions"]
    return np.asarray(sorted(set().union(*[regions[k] for k in NOSE_BASE_PARTS])), np.int64)


def nostril_cavity_vertices(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Modelin burun deliği cebi vertex'leri: dokunun kullandığı ortam örtmesi ölçütüyle (ağırlık > 0,5)."""
    from app.pipeline.texture.projection import Visibility, flame_nostril_cavity

    weight, _ = flame_nostril_cavity(vertices, normals, Visibility(vertices, faces))
    return np.flatnonzero(weight > 0.5)


def region_map(render: Render, flame_faces: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """(H, W) piksel → REGIONS indeksi; pikselin üçgeninde en ağır köşenin bölgesi."""
    out = np.full(render.hit.shape, -1, np.int64)
    corners = flame_faces[render.face[render.hit]]
    heaviest = np.argmax(render.bary[render.hit], axis=1)
    out[render.hit] = labels[corners[np.arange(len(corners)), heaviest]]
    return out


# ---------------------------------------------------------------- kamera


def camera_matrix(focal: float, width: int, height: int) -> np.ndarray:
    return np.array([[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]])


def estimate_camera(
    slot: str,
    obs: Any,
    points: np.ndarray,
    normals: np.ndarray,
    mp_indices: np.ndarray,
    size: tuple[int, int],
    focal: float,
) -> tuple[Camera, int, float, bool] | None:
    """PnP ile kamera: (kamera, nokta sayısı, medyan artık px, burun noktası kullanıldı mı). Burunun şekil
    noktaları girmez. YOLO-pose gözleminde (profil) burun dışı yakın taraf noktaları girer; 5'ten azsa bütün
    geçerli noktalar (o zaman burun hatası kameraya karışabilir: dördüncü değer True)."""
    import cv2

    width, height = size
    k_mat = camera_matrix(focal, width, height)
    pts2d = obs.landmarks_px[mp_indices].astype(np.float64)
    use = np.isfinite(pts2d).all(axis=1)
    if obs.valid is not None:
        use &= obs.valid[mp_indices]
    min_points, nose_used = MIN_PNP_POINTS, False
    if getattr(obs, "source", "mediapipe") == "mediapipe":
        from app.pipeline.flame.embedding import EYE_MP_SET

        use &= np.isin(mp_indices, sorted(EYE_MP_SET | set(LIP_MP) | set(PNP_EXTRA_MP)))
    else:
        anchors = use & np.isin(mp_indices, PROFILE_ANCHOR_MP)
        if int(anchors.sum()) >= MIN_PROFILE_ANCHORS:
            use, min_points = anchors, MIN_PROFILE_ANCHORS
        else:
            nose_used = True

    def solve(sel: np.ndarray, guess: tuple[np.ndarray, np.ndarray] | None) -> tuple | None:
        if int(sel.sum()) < min_points:
            return None
        obj, img = np.ascontiguousarray(points[sel]), np.ascontiguousarray(pts2d[sel])
        if guess is None:  # SQPnP: az noktada da küresel en iyi (EPnP 5 noktada kararsız)
            ok, rvec, tvec = cv2.solvePnP(obj, img, k_mat, None, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                return None
        else:
            rvec, tvec = guess
        ok, rvec, tvec = cv2.solvePnP(
            obj, img, k_mat, None, rvec=rvec.copy(), tvec=tvec.copy(), useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )  # fmt: skip
        if not ok or not 0.08 < float(tvec[2, 0]) < 5.0:
            return None
        return rvec, tvec

    sol = solve(use, None)
    if sol is None:
        return None
    rot = cv2.Rodrigues(sol[0])[0]
    view = (-rot.T @ sol[1].ravel()) - points
    view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-12)
    facing = use & (np.einsum("ij,ij->i", normals, view) > BACKFACE_DOT)
    refined = solve(facing, sol)
    if refined is not None:
        sol, use = refined, facing
    rot = cv2.Rodrigues(sol[0])[0]
    resid = np.linalg.norm(
        project(points, Camera(slot, k_mat, rot, sol[1].ravel(), width, height))[0] - pts2d, axis=1
    )
    keep = use & (resid <= max(3.0 * float(np.median(resid[use])), 3.0))
    if min_points <= int(keep.sum()) < int(use.sum()):
        refined = solve(keep, sol)
        if refined is not None:
            sol, use = refined, keep
    rot = cv2.Rodrigues(sol[0])[0]
    cam = Camera(slot, k_mat, rot, sol[1].ravel().astype(np.float64), width, height)
    resid = np.linalg.norm(project(points[use], cam)[0] - pts2d[use], axis=1)
    return cam, int(use.sum()), float(np.median(resid)), nose_used


def align_profile_camera(
    cam: Camera,
    model: EvalModel,
    flame_faces: np.ndarray,
    person: np.ndarray,
    below_chin: float | None = None,
) -> tuple[Camera, dict[str, Any]]:
    """±90°: PnP kamerasını burunsuz ön kontura (alından çeneye) 2B benzerlikle hizalar
    (texture/profile_align.register_profile). Ölçülen burun bandı hizaya girmez. below_chin: modelin konturu çene
    ucunun bu kadar altında biter (glabella–çene açıklığının oranı); None → akışın varsayılanı.

    Düzlem dışı açılar (yükseklik, sapma) PnP'den kalır ve zayıf belirlidir: gerçek profillerde yüksekliği ±10°
    oynatmak burun kontur hatasını ±0,1 mm, IoU'yu 0,85–0,92 arasında değiştirdi (8 Aralık). Hizanın gerektirdiği
    dönme ve ölçek büyükse modelin profil hattı (alın, çene) fotoğrafla uyuşmuyordur: yazılır."""
    from app.pipeline.texture.profile_align import flame_profile_anchors, register_profile

    anchors = flame_profile_anchors(model.flame_vertices, flame_faces)
    extra = {} if below_chin is None else {"below_chin": below_chin}
    reg = (
        register_profile(model.flame_vertices, flame_faces, cam, person, anchors, **extra)
        if anchors
        else None
    )
    if reg is None:
        return cam, {"method": "pnp (contour alignment failed)"}
    return reg.camera, {
        "method": "pnp+contour",
        "contour_fit_px": reg.after_px,
        "contour_scale": reg.scale,
        "contour_rotation_deg": reg.rotation_deg,
    }


def camera_angles(cam: Camera, head_center: np.ndarray) -> tuple[float, float]:
    """(yaw, pitch) derece. Yaw + = kamera kişinin sağında (−X); pitch + = kamera yukarıdan bakıyor."""
    d = cam.center - head_center
    return math.degrees(math.atan2(-d[0], d[2])), math.degrees(math.atan2(d[1], math.hypot(d[0], d[2])))


# ---------------------------------------------------------------- görünüm ölçüleri


def _mm(px: np.ndarray | float, z: np.ndarray | float, focal: float) -> np.ndarray | float:
    return np.asarray(px) * np.asarray(z) / focal * 1000.0


def landmark_errors(
    obs: Any, cam: Camera, points: np.ndarray, mp_indices: np.ndarray, render: Render
) -> dict[str, float]:
    """Görünen gömülü noktaların fotoğraftaki yerlerine uzaklığı (mm). MediaPipe'ın yüz konturu noktaları
    görünüme göre kayar (görünen kenara oturur); çene ucu dışında sayılmaz."""
    from app.pipeline.flame.embedding import CONTOUR_MP_SET, EYE_MP_SET, NOSE_MP_SET

    proj, z = project(points, cam)
    target = obs.landmarks_px[mp_indices].astype(np.float64)
    ok = np.isfinite(target).all(axis=1) & (z > 0)
    if obs.valid is not None:
        ok &= obs.valid[mp_indices]
    if getattr(obs, "source", "mediapipe") == "mediapipe":
        ok &= ~np.isin(mp_indices, sorted(CONTOUR_MP_SET - {152}))
    h, w = render.hit.shape
    inside = (proj[:, 0] >= 0) & (proj[:, 0] <= w - 1) & (proj[:, 1] >= 0) & (proj[:, 1] <= h - 1)
    xi = np.clip(np.round(proj[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(proj[:, 1]).astype(int), 0, h - 1)
    ok &= inside & (z <= render.depth[yi, xi] + OCCLUSION_TOL_M)  # çizimde önünde başka yüzey yok
    if int(ok.sum()) < 3:
        return {}
    err = _mm(np.linalg.norm(proj - target, axis=1), z, cam.K[0, 0])
    out = {
        "landmark_mm": float(err[ok].mean()),
        "landmark_max_mm": float(err[ok].max()),
        "landmarks": int(ok.sum()),
    }
    for key, group in (("nose", NOSE_MP_SET), ("eye", EYE_MP_SET), ("lip", set(LIP_MP))):
        sel = ok & np.isin(mp_indices, sorted(group))
        if sel.any():
            out[f"landmark_{key}_mm"] = float(err[sel].mean())
    out.update(eye_aperture_errors(proj, z, target, ok, mp_indices, cam.K[0, 0]))
    return out


def eye_aperture_errors(
    proj: np.ndarray, z: np.ndarray, target: np.ndarray, ok: np.ndarray, mp_indices: np.ndarray, focal: float
) -> dict[str, float]:
    """Kapak açıklığı farkı (mm, + = model daha açık) ve üst kapağın yeri (+ = modelde yukarıda), fotoğraftaki
    alt → üst kapak yönünde (baş eğikse de doğru). Bir gözün dört noktası da görünmüyorsa o göz sayılmaz."""
    pos = {int(m): i for i, m in enumerate(mp_indices)}
    signed, upper = [], []
    for up_mp, lo_mp in EYE_LID_MP:
        if any(m not in pos for m in (*up_mp, *lo_mp)):
            continue
        iu, il = [pos[m] for m in up_mp], [pos[m] for m in lo_mp]
        if not ok[iu + il].all():
            continue
        top, bottom = target[iu].mean(axis=0), target[il].mean(axis=0)
        photo_px = float(np.linalg.norm(top - bottom))
        if photo_px < 1.0:  # kapalı göz: yön tanımsız
            continue
        axis = (top - bottom) / photo_px
        model_px = float((proj[iu].mean(axis=0) - proj[il].mean(axis=0)) @ axis)
        depth = float(z[iu + il].mean())
        signed.append(float(_mm(model_px - photo_px, depth, focal)))
        upper.append(float(_mm((proj[iu].mean(axis=0) - top) @ axis, depth, focal)))
    if not signed:
        return {}
    return {
        "eye_aperture_mm": float(np.mean(np.abs(signed))),
        "eye_aperture_signed_mm": float(np.mean(signed)),
        "eye_upper_lid_mm": float(np.mean(upper)),
        "eyes_measured": len(signed),
    }


def eye_opening_errors(
    obs: Any, cam: Camera, render: Render, flame_faces: np.ndarray, vertices: np.ndarray
) -> dict[str, float]:
    """Gömmeden bağımsız göz ölçüsü: çizimde görünen göz küresi ile fotoğraftaki MediaPipe göz konturunun (16 nokta,
    kapak kenarı) örtüşmesi. Gömme noktaları modelin gerçek açıklığına oturmasa da (9 Aralık: alt kapak ve dış köşe
    noktaları 3–5 mm kayıktı) bu ölçü açıklığın kendisini görür.

    Göz başına: IoU; `eye_opening_missing` konturun küreyle kaplanmayan payı, `eye_opening_spill` kürenin kontur
    dışında kalan payı; merkez farkı (model − foto, mm): `eye_opening_axis_mm` göz ekseni boyunca (+ = dış köşeye),
    `eye_opening_perp_mm` dik (+ = görüntüde aşağı). Kontur gözyaşı etini de içerir: tam oturan modelde de IoU 1
    olmaz. Kameraya dönük olmayan ya da çizimde küresi görünmeyen göz sayılmaz."""
    import cv2

    lm = np.asarray(obs.landmarks_px, np.float64)
    valid = None if obs.valid is None else np.asarray(obs.valid)
    h, w = render.hit.shape
    face_ids = np.where(render.hit, render.face, 0)
    corners = flame_faces[face_ids]  # (H, W, 3)
    rows: list[tuple[float, float, float, float, float]] = []
    for contour, (lo, hi), side in EYE_OPENING:
        idx = list(contour)
        if (
            len(lm) <= max(idx)
            or not np.isfinite(lm[idx]).all()
            or (valid is not None and not valid[idx].all())
        ):
            continue
        center = vertices[lo:hi].mean(axis=0)
        out_dir = np.array(
            [side * math.sin(math.radians(EYE_OUTWARD_DEG)), 0.0, math.cos(math.radians(EYE_OUTWARD_DEG))]
        )
        to_cam = cam.center - center
        if float(out_dir @ to_cam) / max(float(np.linalg.norm(to_cam)), 1e-9) < EYE_OPENING_MIN_FACING:
            continue
        poly = np.zeros((h, w), np.uint8)
        cv2.fillPoly(poly, [np.round(lm[idx]).astype(np.int32)], 1)
        photo = poly.astype(bool)
        model = render.hit & ((corners >= lo) & (corners < hi)).all(axis=-1)
        if int(photo.sum()) < EYE_OPENING_MIN_PX or int(model.sum()) < EYE_OPENING_MIN_PX:
            continue
        inter = float((photo & model).sum())
        iou = inter / float((photo | model).sum())
        missing = 1.0 - inter / float(photo.sum())
        spill = 1.0 - inter / float(model.sum())
        inner, outer = lm[contour[8]], lm[contour[0]]
        axis = (outer - inner) / max(float(np.linalg.norm(outer - inner)), 1e-9)
        perp = np.array([-axis[1], axis[0]])
        if perp[1] < 0:
            perp = -perp  # görüntüde aşağı
        ys, xs = np.nonzero(model)
        yp, xp = np.nonzero(photo)
        delta = np.array([xs.mean() - xp.mean(), ys.mean() - yp.mean()])
        depth = float(np.median(render.depth[model]))
        rows.append(
            (
                iou,
                missing,
                spill,
                float(_mm(delta @ axis, depth, cam.K[0, 0])),
                float(_mm(delta @ perp, depth, cam.K[0, 0])),
            )
        )
    if not rows:
        return {}
    arr = np.asarray(rows)
    return {
        "eye_opening_iou": float(arr[:, 0].mean()),
        "eye_opening_missing": float(arr[:, 1].mean()),
        "eye_opening_spill": float(arr[:, 2].mean()),
        "eye_opening_axis_mm": float(arr[:, 3].mean()),
        "eye_opening_perp_mm": float(arr[:, 4].mean()),
        "eye_opening_eyes": len(rows),
    }


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=128)
    p = hist.astype(np.float64) / max(int(hist.sum()), 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0, m0 = np.cumsum(p), np.cumsum(p * centers)
    between = (m0[-1] * w0 - m0) ** 2 / np.maximum(w0 * (1.0 - w0), 1e-12)
    return float(centers[int(np.argmax(between))])


def nostril_errors(
    render: Render,
    photo_rgb: np.ndarray,
    flame_faces: np.ndarray,
    cavity_vertices: np.ndarray,
    base_vertices: np.ndarray,
    focal: float,
) -> dict[str, float]:
    """Burun deliği şekli ve rengi (1.6, A4). Arama bölgesi, çizimde görünen burun deliği cebinin NOSTRIL_MARGIN_MM
    çevresidir. Fotoğraf ve model çizimi kendi Otsu eşiğiyle delik (koyu) ve deri diye ayrılır: alttan bakışta
    fotoğrafın burun tabanı gölgede, modelinki aydınlık olabildiği için ortak eşik kullanılmaz.

    `nostril_iou` iki delik maskesinin örtüşmesi; `nostril_area_ratio` model / foto delik alanı; `nostril_offset_mm`
    sağ ve sol deliğin merkez farkının ortalaması (mm); `nostril_contrast_diff` (deri − delik) L* farkı, model −
    foto (− = modelde delik deriden daha az ayrışıyor). Kolumellanın iki yanına düşen lekeler o yanın deliğidir."""
    import cv2

    hit = render.hit
    if render.rgb is None or not hit.any():
        return {}
    corners = flame_faces[np.where(hit, render.face, 0)]
    cavity = hit & (np.isin(corners, cavity_vertices).sum(axis=-1) >= 2)
    base = hit & (np.isin(corners, base_vertices).sum(axis=-1) >= 2)
    if int(cavity.sum()) < 30 or not base.any():
        return {}
    mm_px = float(np.median(render.depth[base])) / focal * 1000.0
    r = max(1, round(NOSTRIL_MARGIN_MM / mm_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    region = (cv2.dilate(cavity.astype(np.uint8), kernel) > 0) & hit
    lp = metrics.srgb_to_lab(cv2.GaussianBlur(photo_rgb.astype(np.float32) / 255.0, (0, 0), 1.0))[..., 0]
    lm = metrics.srgb_to_lab(cv2.GaussianBlur(render.rgb.astype(np.float32), (0, 0), 1.0))[..., 0]
    photo_hole = region & (lp < _otsu(lp[region]))
    model_hole = region & (lm < _otsu(lm[region]))
    mid_x = float(np.median(np.nonzero(cavity)[1]))

    def sides(mask: np.ndarray) -> dict[str, tuple[float, np.ndarray]]:
        n, _lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        out: dict[str, tuple[float, np.ndarray]] = {}
        big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] * mm_px**2 >= NOSTRIL_MIN_BLOB_MM2]
        for side in ("right", "left"):  # kolumellanın görüntüde solu / sağı
            idx = [i for i in big if (cen[i][0] < mid_x) == (side == "right")]
            if idx:
                area = np.array([float(st[i, cv2.CC_STAT_AREA]) for i in idx])
                out[side] = (float(area.sum()), (area[:, None] * cen[idx]).sum(axis=0) / area.sum())
        return out

    ps, ms = sides(photo_hole), sides(model_hole)
    common = [s for s in ("right", "left") if s in ps and s in ms]
    if not common:
        return {}
    photo_area = sum(ps[s][0] for s in common)
    model_area = sum(ms[s][0] for s in common)
    offset = float(np.mean([np.linalg.norm(ms[s][1] - ps[s][1]) for s in common])) * mm_px
    union = float((photo_hole | model_hole).sum())
    contrast_photo = float(lp[region & ~photo_hole].mean() - lp[photo_hole].mean())
    contrast_model = float(lm[region & ~model_hole].mean() - lm[model_hole].mean())
    return {
        "nostril_iou": float((photo_hole & model_hole).sum()) / max(union, 1.0),
        "nostril_area_ratio": model_area / max(photo_area, 1.0),
        "nostril_offset_mm": offset,
        "nostril_contrast_diff": contrast_model - contrast_photo,
        "nostrils_measured": len(common),
    }


def _mp_points(
    obs: Any, cam: Camera, points: np.ndarray, mp_indices: np.ndarray, wanted: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(modelin izdüşümü, derinlik, fotoğraftaki yer); nokta eksik ya da geçersizse None."""
    index = {int(m): i for i, m in enumerate(mp_indices)}
    if any(m not in index for m in wanted):
        return None
    photo = obs.landmarks_px[list(wanted)].astype(np.float64)
    if not np.isfinite(photo).all() or (obs.valid is not None and not obs.valid[list(wanted)].all()):
        return None
    proj, z = project(points[[index[m] for m in wanted]], cam)
    return proj.astype(np.float64), z, photo


def nose_base_errors(obs: Any, cam: Camera, points: np.ndarray, mp_indices: np.ndarray) -> dict[str, float]:
    """Önden/alttan: burun genişliği farkı (kanatların en geniş noktaları) ve kanat noktalarının konum hatası."""
    got = _mp_points(obs, cam, points, mp_indices, ALAR_MP)
    if got is None:
        return {}
    proj, z, photo = got
    f = cam.K[0, 0]
    width_model = np.linalg.norm(proj[2] - proj[3])
    width_photo = np.linalg.norm(photo[2] - photo[3])
    signed = float(_mm(width_model - width_photo, z[2:].mean(), f))
    return {
        "nose_width_mm": abs(signed),
        "nose_width_signed_mm": signed,  # + = model geniş
        "alar_position_mm": float(_mm(np.linalg.norm(proj - photo, axis=1), z, f).mean()),
    }


def ridge_errors(obs: Any, cam: Camera, points: np.ndarray, mp_indices: np.ndarray) -> dict[str, float]:
    """Burun sırtının (nasion → uç) gerçek burna göre yanal sapması. Yanal eksen fotoğrafta sağ göz dış
    köşesinden sol gözünkine (+ = kişinin solu, +X)."""
    got = _mp_points(obs, cam, points, mp_indices, RIDGE_MP)
    eyes = obs.landmarks_px[[33, 263]].astype(np.float64)
    if got is None or not np.isfinite(eyes).all():
        return {}
    proj, z, photo = got
    axis = eyes[1] - eyes[0]
    axis /= max(float(np.linalg.norm(axis)), 1e-9)
    lateral = _mm((proj - photo) @ axis, z, cam.K[0, 0])
    return {
        "ridge_lateral_mm": float(np.abs(lateral).max()),
        "ridge_lateral_signed_mm": float(lateral.mean()),
    }


def profile_shape_priors(
    model: EvalModel, flame_faces: np.ndarray, anchors: dict[str, np.ndarray]
) -> dict[str, np.ndarray] | None:
    """Profil biçiminin çene pencereleri için modelin noktaları (3B, metre): profil hizasının noktaları
    (glabella, nasion, pronasale, subnasale, çene ucu) ve gömmeden alt dudak (PROFILE_SHAPE_MP)."""
    from app.pipeline.flame.embedding import load_mp_flame_embedding

    emb = load_mp_flame_embedding()
    mp = [int(m) for m in np.asarray(emb.mp_indices)]
    if any(m not in mp for ids in PROFILE_SHAPE_MP.values() for m in ids):
        return None
    pts = emb.evaluate_numpy(model.flame_vertices, flame_faces)
    out = {k: np.asarray(v, np.float64) for k, v in anchors.items()}
    for name, ids in PROFILE_SHAPE_MP.items():
        out[name] = np.mean([pts[mp.index(m)] for m in ids], axis=0).astype(np.float64)
    return out


def profile_errors(
    model: EvalModel,
    flame_faces: np.ndarray,
    cam: Camera,
    render: Render,
    person: np.ndarray,
    hair: np.ndarray,
) -> dict[str, float]:
    """±90°: burun bandında (nasion → subnasale) ön kontur uzaklığı ve alından çene altına silüet IoU'su.
    IoU'da fotoğrafın saç pikselleri sayılmaz: modelde saç yok (Faz 2'ye kadar)."""
    from app.pipeline.texture.profile_align import flame_profile_anchors

    anchors = flame_profile_anchors(model.flame_vertices, flame_faces)
    if anchors is None:
        return {}
    names = ("glabella", "nasion", "subnasale", "chin", "pronasale")
    px, z = project(np.stack([anchors[n] for n in names]), cam)
    at = dict(zip(names, px.astype(np.float64), strict=True))
    center, _ = project(model.flame_vertices[:FLAME_HEAD_VERTEX_COUNT].mean(axis=0, keepdims=True), cam)
    face_right = bool(at["pronasale"][0] > center[0, 0])
    photo = metrics.largest_component(person)
    mesh = metrics.largest_component(render.hit)
    contour_m = metrics.front_contour(mesh, face_right)
    contour_p = metrics.front_contour(photo, face_right)
    px_per_mm = cam.K[0, 0] / float(z[names.index("pronasale")]) / 1000.0
    out: dict[str, float] = {}
    band = (at["nasion"][1], at["subnasale"][1])
    dist = metrics.contour_distance_px(contour_m, contour_p, band)
    offset = metrics.contour_offset_px(contour_m, contour_p, band, face_right)
    if dist is not None:
        out["profile_contour_mm"] = dist[0] / px_per_mm
        out["profile_contour_max_mm"] = dist[1] / px_per_mm
    if offset is not None:
        out["profile_contour_signed_mm"] = offset / px_per_mm  # + = modelin burnu önde
    span = at["chin"][1] - at["glabella"][1]
    if span > 20:
        rows = np.arange(person.shape[0])[:, None]
        care = (rows >= at["glabella"][1] - 0.3 * span) & (rows <= at["chin"][1] + 0.1 * span) & ~hair
        iou = metrics.masked_iou(mesh, photo, care)
        if iou is not None:
            out["profile_iou"] = iou
    return out


def profile_shape_errors(
    model: EvalModel,
    flame_faces: np.ndarray,
    cam: Camera,
    renderer: Any,
    photo_rgb: np.ndarray,
    masks: Any,
) -> dict[str, float]:
    """±90° profil biçimi, tanı (eval/profile.py): çene burun ucuna göre ve burnun bölümleri, model − foto.

    Kendi hizasıyla ölçülür: PnP kamerası (cam) giysisiz kişi maskesine, çene altı olmadan hizalanır
    (PROFILE_SHAPE_BELOW_CHIN; ana ölçülerin hizası çene altını kullanır ve ölçeği kareden kareye oynar). Fotoğraf
    maskesi görüntünün kenarına oturtulur (profile.refine_silhouette; giysi kesin arka plan). renderer: modelin
    render.Renderer'ı. Hiza tutmazsa ya da noktalar kameranın arkasına düşerse boş."""
    from app.eval import profile
    from app.pipeline.flame.embedding import find_anatomical_flame_vertices
    from app.pipeline.texture.profile_align import flame_profile_anchors

    clothes = getattr(masks, "clothes", None)
    person = masks.person if clothes is None else masks.person & ~clothes  # modelde giysi yok
    cam, info = align_profile_camera(cam, model, flame_faces, person, PROFILE_SHAPE_BELOW_CHIN)
    anchors = flame_profile_anchors(model.flame_vertices, flame_faces)
    priors = profile_shape_priors(model, flame_faces, anchors) if anchors else None
    if info["method"] != "pnp+contour" or anchors is None or priors is None:
        return {}
    lms = find_anatomical_flame_vertices()
    tip = anchors["pronasale"]
    points = np.stack(
        [
            *(priors[n] for n in profile.CHIN_PRIORS),
            *(model.flame_vertices[lms[n]] for n in profile.NOSE_POINTS),
            model.flame_vertices[:FLAME_HEAD_VERTEX_COUNT].mean(axis=0),
            tip,
            tip + np.array([0.0, 0.0, 0.01]),  # kameranın ön yönü: burun ucunda +Z (ileri)
        ]
    )
    pts_px, pts_z = project(points, cam)
    if (pts_z <= 0).any():
        return {}
    pts_px = pts_px.astype(np.float64)
    k, n = len(profile.CHIN_PRIORS), len(profile.NOSE_POINTS)
    priors_px = dict(zip(profile.CHIN_PRIORS, pts_px[:k], strict=True))
    nose_px = dict(zip(profile.NOSE_POINTS, pts_px[k : k + n], strict=True))
    face_right = bool(pts_px[-2][0] > pts_px[-3][0])
    px_per_mm = cam.K[0, 0] / float(pts_z[-2]) / 1000.0
    mesh = metrics.largest_component(renderer.render(cam, color=False).hit)
    photo = metrics.largest_component(person)
    if photo_rgb.shape[:2] == photo.shape:
        photo = metrics.largest_component(profile.refine_silhouette(photo_rgb, photo, px_per_mm, clothes))
    ahead = pts_px[-1] - pts_px[-2]
    return profile.shape_errors(photo, mesh, face_right, priors_px, nose_px, ahead, px_per_mm)


def color_errors(render: Render, photo_rgb: np.ndarray, masks: Any, regions: np.ndarray) -> dict[str, Any]:
    """Bölge bölge ΔE2000 (bulanıklaştırılmış görüntülerde piksel başına, bölgede medyan), parlaklık farkı ve
    keskinlik oranı. Yalnız fotoğrafın deri piksellerinde (saç, kaş, göz, gözlük dışı) ve silüet kenarından uzakta."""
    import cv2

    if render.rgb is None:
        return {}
    k = 2 * EDGE_MARGIN_PX + 1
    inside = cv2.erode(render.hit.astype(np.uint8), np.ones((k, k), np.uint8)) > 0

    def part(name: str) -> np.ndarray:
        m = getattr(masks, name, None)
        return np.zeros(render.hit.shape, bool) if m is None else m

    skin = (masks.face_skin | part("mp_face_skin") | part("body_skin")) & ~masks.hair
    skin &= ~(part("eyeglasses") | part("eye") | part("eyebrow"))
    valid = inside & skin

    photo = photo_rgb.astype(np.float32) / 255.0
    hit = render.hit.astype(np.float32)

    def blur(img: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(img, (0, 0), COLOR_BLUR_SIGMA_PX)

    model_blur = blur(render.rgb * hit[..., None]) / np.maximum(blur(hit), 1e-6)[..., None]
    lab_model, lab_photo = metrics.srgb_to_lab(model_blur), metrics.srgb_to_lab(blur(photo))
    de: dict[str, float] = {}
    dl: dict[str, float] = {}
    for i, name in enumerate(REGIONS):
        sel = valid & (regions == i)
        if int(sel.sum()) >= MIN_REGION_PX:
            de[name] = float(np.median(metrics.ciede2000(lab_model[sel], lab_photo[sel])))
            dl[name] = float((lab_model[sel, 0] - lab_photo[sel, 0]).mean())
    out: dict[str, Any] = {"color_de2000": de, "lightness_diff": dl}
    lab_rel = relative_lab(model_blur, blur(photo), valid & (regions >= 0))
    if lab_rel is not None:
        rel: dict[str, float] = {}
        for i, name in enumerate(REGIONS):
            sel = valid & (regions == i)
            if int(sel.sum()) >= MIN_REGION_PX:
                rel[name] = float(np.median(metrics.ciede2000(lab_rel[sel], lab_photo[sel])))
        out["color_de2000_rel"] = rel
    face = valid & np.isin(regions, [REGIONS.index(r) for r in SHARPNESS_REGIONS])
    sharp = metrics.sharpness_ratio(
        metrics.srgb_to_lab(render.rgb)[..., 0], metrics.srgb_to_lab(photo)[..., 0], face, MIN_REGION_PX
    )
    if sharp is not None:
        out["sharpness_ratio"] = sharp
    return out


def relative_lab(model_rgb: np.ndarray, photo_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Modelin L*a*b*'ı, maskedeki piksellerde fotoğrafa uydurulmuş tek kanal kazancıyla (doğrusal RGB, medyan
    oranı; COLOR_GAIN_RANGE'e kırpılır). Maske küçükse None."""
    if int(mask.sum()) < MIN_REGION_PX:
        return None
    lin_m, lin_p = metrics.srgb_to_linear(model_rgb), metrics.srgb_to_linear(photo_rgb)
    gain = np.median(lin_p[mask], axis=0) / np.maximum(np.median(lin_m[mask], axis=0), 1e-6)
    gain = np.clip(gain, *COLOR_GAIN_RANGE)
    return metrics.srgb_to_lab(metrics.linear_to_srgb(lin_m * gain))


# ---------------------------------------------------------------- akış


def evaluate(
    model: EvalModel, setb_dir: Path, progress: Callable[[str], None] | None = None
) -> dict[str, Any]:
    """Set B klasöründeki her görünümü ölçer; görünüm sonuçları, özet, hedefler ve mesh kusurları döner."""
    from app.eval.defects import mesh_defects
    from app.pipeline.export import vertex_normals
    from app.pipeline.flame.embedding import load_mp_flame_embedding
    from app.pipeline.flame.model import load_flame_data

    flame_faces = load_flame_data().faces.astype(np.int64)
    if model.flame_faces.shape != flame_faces.shape or not np.array_equal(model.flame_faces, flame_faces):
        raise ModelError("GLB yüzleri FLAME topolojisiyle aynı sırada değil")
    if not np.isfinite(model.flame_vertices).all():
        raise ModelError("modelde konumu olmayan ya da bozuk FLAME vertex'i var")
    photos = find_setb(setb_dir)
    context = {
        "renderer": Renderer(model.glb),
        "embedding": load_mp_flame_embedding(),
        "normals": vertex_normals(model.flame_vertices, flame_faces).astype(np.float64),
        "labels": flame_region_labels(),
        "flame_faces": flame_faces,
    }
    context["nostril_cavity"] = nostril_cavity_vertices(
        model.flame_vertices.astype(np.float64), flame_faces, context["normals"]
    )
    views: dict[str, dict[str, Any]] = {}
    for slot in SETB_VIEWS:
        if slot not in photos:
            views[slot] = {"status": "missing"}
            continue
        results: list[dict[str, Any]] = []
        for i, path in enumerate(photos[slot]):
            if progress:
                progress(slot if len(photos[slot]) == 1 else f"{slot} ({i + 1}/{len(photos[slot])})")
            try:
                results.append(evaluate_view(slot, path, model, context))
            except Exception as exc:  # bir karenin hatası ölçümü durdurmaz
                log.exception("görünüm ölçülemedi: %s (%d. kare)", slot, i + 1)
                results.append({"status": "error", "detail": type(exc).__name__})
        views[slot] = merge_frames(results)
    if progress:
        progress("kusurlar")
    defects = mesh_defects(model.flame_vertices, model.flame_faces, flame_faces, context["labels"], REGIONS)
    summary = summarize(views, defects)
    return {"views": views, "defects": defects, "summary": summary, "targets": check_targets(summary)}


def evaluate_view(slot: str, path: Path, model: EvalModel, context: dict[str, Any]) -> dict[str, Any]:
    from app.pipeline import landmarks, segmentation
    from app.pipeline.fitting.multiview_fit import _initial_focal_px  # akışın odak varsayımı
    from app.pipeline.flame.embedding import is_oblique_observation
    from app.pipeline.io import load_image

    image = load_image(path)
    rgb = image.rgb
    h, w = rgb.shape[:2]
    obs = landmarks.detect_with_fallback(rgb, slot)
    if obs is None:
        return {"status": "no_face"}
    flame_faces = context["flame_faces"]
    emb = context["embedding"].for_view(is_oblique_observation(obs))
    corners = flame_faces[emb.face_indices]
    points = np.einsum("ki,kij->kj", emb.bary_coords.astype(np.float64), model.flame_vertices[corners])
    normals = np.einsum("ki,kij->kj", emb.bary_coords.astype(np.float64), context["normals"][corners])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    focal = _initial_focal_px(w, h, image.focal_35mm)
    fit = estimate_camera(slot, obs, points, normals, emb.mp_indices, (w, h), focal)
    if fit is None:
        return {"status": "pnp_failed", "landmark_source": obs.source}
    cam, n_points, resid_px, nose_used = fit
    masks = segmentation.segment(rgb)
    profile_info: dict[str, Any] = {"method": "pnp"}
    pnp_cam = cam
    if slot in PROFILE_VIEWS:
        cam, profile_info = align_profile_camera(cam, model, flame_faces, masks.person)
    render = context["renderer"].render(cam)
    yaw, pitch = camera_angles(cam, model.flame_vertices[:FLAME_HEAD_VERTEX_COUNT].mean(axis=0))
    exif = bool(image.focal_35mm and 14.0 <= image.focal_35mm <= 120.0)
    out: dict[str, Any] = {
        "status": "ok",
        "landmark_source": obs.source,
        "camera": {
            "yaw_deg": yaw,
            "pitch_deg": pitch,
            **profile_info,
            "pnp_points": n_points,
            "pnp_nose_points": nose_used,
            "pnp_residual_px": resid_px,
            "focal": "exif" if exif else "default",
        },
    }
    out.update(landmark_errors(obs, cam, points, emb.mp_indices, render))
    if obs.source == "mediapipe":
        out.update(eye_opening_errors(obs, cam, render, flame_faces, model.flame_vertices))
    if obs.source == "mediapipe" and slot in NOSE_BASE_VIEWS:
        out.update(nose_base_errors(obs, cam, points, emb.mp_indices))
    if obs.source == "mediapipe" and slot in RIDGE_VIEWS:
        out.update(ridge_errors(obs, cam, points, emb.mp_indices))
    if slot in PROFILE_VIEWS:
        out.update(profile_errors(model, flame_faces, cam, render, masks.person, masks.hair))
        out.update(profile_shape_errors(model, flame_faces, pnp_cam, context["renderer"], rgb, masks))
    out.update(color_errors(render, rgb, masks, region_map(render, flame_faces, context["labels"])))
    if slot in NOSTRIL_VIEWS:
        out.update(
            nostril_errors(render, rgb, flame_faces, context["nostril_cavity"], nose_base_vertices(), cam.K[0, 0])
        )
    return out


# ---------------------------------------------------------------- özet


def _values(views: dict[str, dict[str, Any]], key: str, slots: tuple[str, ...] = SETB_VIEWS) -> list[float]:
    return [float(views[s][key]) for s in slots if s in views and views[s].get(key) is not None]


def summarize(views: dict[str, dict[str, Any]], defects: dict[str, Any]) -> dict[str, Any]:
    """§2.2 ölçüleri: görünümlerin ortalaması (renk ve keskinlikte medyan)."""

    def mean(xs: list[float]) -> float | None:
        return float(np.mean(xs)) if xs else None

    by_region: dict[str, float] = {}
    by_region_rel: dict[str, float] = {}
    light: dict[str, float] = {}
    for name in REGIONS:
        de = [v["color_de2000"][name] for v in views.values() if name in v.get("color_de2000", {})]
        rel = [v["color_de2000_rel"][name] for v in views.values() if name in v.get("color_de2000_rel", {})]
        dl = [v["lightness_diff"][name] for v in views.values() if name in v.get("lightness_diff", {})]
        if de:
            by_region[name] = float(np.median(de))
            light[name] = float(np.mean(dl))
        if rel:
            by_region_rel[name] = float(np.median(rel))
    sharp = _values(views, "sharpness_ratio")
    ridge = _values(views, "ridge_lateral_mm", RIDGE_VIEWS)
    return {
        "views_measured": sorted(s for s, v in views.items() if v.get("status") == "ok"),
        "profile_contour_mm": mean(_values(views, "profile_contour_mm", PROFILE_VIEWS)),
        "profile_contour_signed_mm": mean(_values(views, "profile_contour_signed_mm", PROFILE_VIEWS)),
        "profile_contour_max_mm": max(_values(views, "profile_contour_max_mm", PROFILE_VIEWS), default=None),
        "profile_iou": mean(_values(views, "profile_iou", PROFILE_VIEWS)),
        # Profil biçimi (model − foto; eval/profile.py): iki profilin ortalaması, işaretli. Hedefsiz, tanı.
        **{k: mean(_values(views, k, PROFILE_VIEWS)) for k in PROFILE_SHAPE_KEYS},
        "nose_width_mm": mean(_values(views, "nose_width_mm", NOSE_BASE_VIEWS)),
        "nose_width_signed_mm": mean(_values(views, "nose_width_signed_mm", NOSE_BASE_VIEWS)),
        "alar_position_mm": mean(_values(views, "alar_position_mm", NOSE_BASE_VIEWS)),
        "color_de2000_median": float(np.median(list(by_region.values()))) if by_region else None,
        "color_de2000_by_region": by_region,
        "color_de2000_rel_median": float(np.median(list(by_region_rel.values()))) if by_region_rel else None,
        "color_de2000_rel_by_region": by_region_rel,
        "lightness_diff_by_region": light,
        "sharpness_ratio": float(np.median(sharp)) if sharp else None,
        # MediaPipe ile YOLO-pose noktaları aynı tanımda değil; YOLO profil hatası ayrı (tanı, hedefsiz)
        "landmark_mm": mean(
            [
                v["landmark_mm"]
                for v in views.values()
                if v.get("landmark_source") == "mediapipe" and v.get("landmark_mm") is not None
            ]
        ),
        "landmark_profile_mm": mean(
            [
                v["landmark_mm"]
                for v in views.values()
                if v.get("landmark_source") == "yolo_pose" and v.get("landmark_mm") is not None
            ]
        ),
        "eye_aperture_mm": mean(_values(views, "eye_aperture_mm")),
        "eye_aperture_signed_mm": mean(_values(views, "eye_aperture_signed_mm")),
        "eye_upper_lid_mm": mean(_values(views, "eye_upper_lid_mm")),
        "eye_opening_iou": mean(_values(views, "eye_opening_iou")),
        "eye_opening_missing": mean(_values(views, "eye_opening_missing")),
        "eye_opening_spill": mean(_values(views, "eye_opening_spill")),
        "eye_opening_axis_mm": mean(_values(views, "eye_opening_axis_mm")),
        "eye_opening_perp_mm": mean(_values(views, "eye_opening_perp_mm")),
        "nostril_iou": mean(_values(views, "nostril_iou", NOSTRIL_VIEWS)),
        "nostril_area_ratio": mean(_values(views, "nostril_area_ratio", NOSTRIL_VIEWS)),
        "nostril_offset_mm": mean(_values(views, "nostril_offset_mm", NOSTRIL_VIEWS)),
        "nostril_contrast_diff": mean(_values(views, "nostril_contrast_diff", NOSTRIL_VIEWS)),
        "ridge_lateral_mm": max(ridge) if ridge else None,
        "defects_total": int(defects["flipped_faces"] + defects["holes"] + defects["spikes"]),
    }


def check_targets(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, (op, target) in TARGETS.items():
        value = summary.get(key)
        met = None if value is None else (value <= target if op == "<=" else value >= target)
        out[key] = {"target": f"{op} {target:g}", "met": met}
    return out


def rounded(obj: Any) -> Any:
    """JSON için 3 ondalığa yuvarlama (mm'de 1 µm): aynı girdide iki çalıştırma aynı metni verir."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else round(float(obj), 3)
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [rounded(v) for v in obj]
    if isinstance(obj, np.generic):
        return rounded(obj.item())
    return obj
