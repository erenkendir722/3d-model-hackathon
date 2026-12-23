"""Tarama için videodan kare seçimi (Faz 2.2). Sahip: Eren.

Yol 1 videodan 24 kare alır, uzun kenarı 1280 px'e küçültür (io.extract_video_frames); tarama için az ve küçük.

İki geçiş, bellekte tam çözünürlüklü birkaç kare durur:
1. Video çözülür; her karede netlik, SCAN_POSE_STEP_S'de bir baş yönü (MediaPipe yaw) ölçülür. Kısa süren ve
   komşularından kopuk yüzler sahtedir (başın arkasında saçta yüz bulunabiliyor), atılır (reliable_faces).
2. Yüz görünmeyen yerde kaba yön tahmin edilir (rough_yaw): yüz bir yanda kaybolup öbür yanda çıktıysa kamera başın
   arkasından geçmiştir; aynı yanda çıktıysa gidip dönmüştür.
3. Seçim zamana göredir: SCAN_STEP_S'lik her pencerenin en net karesi. Kamera başın arkasındayken pencere
   SCAN_BACK_STEP_S'dir: koyu saçta öznitelik az, seyrek karede tarama orada kopuyordu (Eren'in ikinci çekimi).
   Kare sayısı SCAN_MAX_FRAMES'i aşarsa (uzun video) bütün pencereler aynı oranda genişler.
4. Seçilen kareler döndürülüp tam çözünürlükte images/ altına, kontrastı artırılmış gri kopyaları GRAY_DIR altına
   yazılır; öznitelikler gri kopyadan çıkarılır (sfm.py).

HDR (HLG) videonun ton eşlemesi burada yapılmaz: poz ve yüzey için gerekmez, doku pişirmesi kendi eşlemesini
yapar (texture_video_tone).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

SCAN_STEP_S = 0.25
SCAN_BACK_STEP_S = 0.1
SCAN_BACK_YAW_DEG = 120.0  # kaba yön bundan büyükse kamera başın arkasındadır
SCAN_MAX_FRAMES = 450
SCAN_POSE_STEP_S = 0.2
SCAN_POSE_EDGE = 640  # baş yönü bu uzun kenarda ölçülür
FACE_RUN_GAP_S = 1.0  # yüz bu kadar kaybolursa ya da
FACE_RUN_JUMP_DEG = 40.0  # art arda iki ölçüm bu kadar sıçrarsa yeni dizi başlar
FACE_RUN_MIN_S = 1.0  # bundan kısa dizi sahte yüz sayılır
FRONT_YAW_DEG = 30.0
CAMERA_DEG_PER_S = 12.0  # kameranın hızı videodan ölçülemezse (camera_speed)
CAMERA_SPEED_RANGE = (4.0, 40.0)
# Ölçülen dönüşlerin bu yüzdeliği. MediaPipe yan dönüşü %5–20 küçük ölçer, medyan hız düşük kalıyordu. Hızlı sanmanın
# bedeli birkaç fazla kare, yavaş sanmanın bedeli başın arkasında seyrek karedir. Eren'in ikinci videosu altı ayrı yerden
# kesildiğinde arkadaki karelerin bulunan payı medyanla %55–97, bununla %85–100 (gerçek kameralara göre).
CAMERA_SPEED_PERCENTILE = 75.0
SCAN_JPEG_QUALITY = 95
GRAY_DIR = "gray"
FRAMES_FILE = "frames.json"


@dataclass
class ScanFrame:
    index: int  # videodaki kare numarası
    t: float  # saniye
    yaw: float  # derece, kaba (yüz yoksa tahmin); 360 ile sarılmaz
    face: bool  # yakınında (SCAN_POSE_STEP_S) güvenilir yüz var mı
    sharpness: float
    file: str  # images/ altındaki dosya adı


def reliable_faces(t: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """(N,) bool: ölçülen yüzlerden (zaman sırasıyla) sahte olmayanlar. Diziler zamanda ya da açıda koptuğu yerden
    bölünür; FACE_RUN_MIN_S'den kısa diziler atılır, en uzunu her zaman kalır."""
    if len(t) == 0:
        return np.zeros(0, bool)
    cut = (np.diff(t) > FACE_RUN_GAP_S) | (np.abs(np.diff(yaw)) > FACE_RUN_JUMP_DEG)
    run = np.concatenate([[0], np.cumsum(cut)])
    length = np.array([np.ptp(t[run == k]) for k in range(run[-1] + 1)])
    good = length >= FACE_RUN_MIN_S
    good[int(np.argmax(length))] = True
    return good[run]


def camera_speed(face_t: np.ndarray, face_yaw: np.ndarray) -> float:
    """Kameranın baş çevresindeki hızı (derece/sn): yüz görünürken ~1 sn arayla ölçülen dönüşlerden, duraklamalar
    sayılmadan (CAMERA_SPEED_PERCENTILE). Çeken kişiden kişiye değişir; yüzsüz yerde kameranın nereye vardığı buna
    göre tahmin edilir."""
    if len(face_t) < 2:
        return CAMERA_DEG_PER_S
    later = np.searchsorted(face_t, face_t + 1.0 - 1e-6)
    i = np.flatnonzero(later < len(face_t))
    j = later[i]
    dt = face_t[j] - face_t[i]
    rate = np.abs(face_yaw[j] - face_yaw[i])[dt <= 1.5] / dt[dt <= 1.5]
    moving = rate[rate > CAMERA_SPEED_RANGE[0]]
    if len(moving) < 5:
        return CAMERA_DEG_PER_S
    return float(np.clip(np.percentile(moving, CAMERA_SPEED_PERCENTILE), *CAMERA_SPEED_RANGE))


def rough_yaw(t: np.ndarray, face_t: np.ndarray, face_yaw: np.ndarray) -> np.ndarray:
    """(N,) t anlarında kameranın kaba yönü, derece. Yüz varken ölçümden doğrusal; yüzsüz aralıkta modül belgesi, adım
    2. Video yüzsüz başlıyor ya da bitiyorsa kamera orada başın yanından arkasına doğru gidiyor (ya da oradan geliyor)
    sayılır. Hiç yüz yoksa 0."""
    if len(face_t) == 0:
        return np.zeros(len(t))
    out = np.interp(t, face_t, face_yaw)
    speed = camera_speed(face_t, face_yaw)
    for end, away in ((face_yaw[0], face_t[0] - t), (face_yaw[-1], t - face_t[-1])):
        if abs(end) >= FRONT_YAW_DEG and away.max() > FACE_RUN_GAP_S:
            outside = away > 0
            out[outside] += np.sign(end) * np.minimum(speed * away[outside], 180.0 - abs(end))
    for k in np.flatnonzero(np.diff(face_t) > FACE_RUN_GAP_S):
        a, b, ya, yb = face_t[k], face_t[k + 1], face_yaw[k], face_yaw[k + 1]
        inside = (t > a) & (t < b)
        if min(abs(ya), abs(yb)) < FRONT_YAW_DEG:  # yüz önden bakarken kayboldu: arkadan geçiş değil
            continue
        u = (t[inside] - a) / (b - a)
        if ya * yb < 0:
            out[inside] = ya + u * (yb + np.sign(ya) * 360.0 - ya)
        else:
            far = min(speed * (b - a) / 2.0, 180.0 - max(abs(ya), abs(yb)))
            out[inside] += np.sign(ya) * max(far, 0.0) * (1.0 - np.abs(2.0 * u - 1.0))
    return out


def yaw_gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """İki yön arasındaki açı, derece (0–180)."""
    return np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)


def select_frames(t: np.ndarray, yaw: np.ndarray, sharpness: np.ndarray) -> list[int]:
    """Bütün kareler arasından seçilenler (artan sıra). Bkz. modül belgesi, adım 3."""
    if len(t) == 0:
        return []
    step = np.where(yaw_gap(yaw, 0.0) > SCAN_BACK_YAW_DEG, SCAN_BACK_STEP_S, SCAN_STEP_S)
    slot = np.concatenate([[0.0], np.cumsum(np.diff(t) / step[:-1])])
    slot *= min(1.0, (SCAN_MAX_FRAMES - 1) / max(slot[-1], 1e-9))
    ids = np.floor(slot + 1e-9).astype(int)
    edges = np.flatnonzero(np.diff(ids)) + 1
    return [int(g[np.argmax(sharpness[g])]) for g in np.split(np.arange(len(t)), edges)]


def contrast_gray(bgr: np.ndarray) -> np.ndarray:
    """Koyu saçın ayrıntısı açılmış gri kopya (gama 0,6 ve CLAHE)."""
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lifted = (255.0 * (gray / 255.0) ** 0.6).astype(np.uint8)
    return cv2.createCLAHE(5.0, (10, 18)).apply(lifted)


def extract_scan_frames(video: Path, out_dir: Path) -> list[ScanFrame]:
    """Seçilen kareleri out_dir/images ve out_dir/GRAY_DIR altına, özeti out_dir/FRAMES_FILE'a yazar.

    Döner: seçilen kareler (zaman sırasıyla). Video açılamazsa ya da kare okunamazsa UnsupportedFileError (io.py)."""
    from concurrent.futures import Future, ThreadPoolExecutor

    import cv2

    from app.pipeline.io import UnsupportedFileError, _resize_long, video_rotation
    from app.pipeline.landmarks import detect

    t0 = time.perf_counter()
    rotate = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(
        video_rotation(video)
    )

    def open_video() -> cv2.VideoCapture:
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise UnsupportedFileError(f"video açılamadı: {video.name}")
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)  # döndürmeyi biz uygularız (io.py ile aynı)
        return cap

    def upright(img: np.ndarray) -> np.ndarray:
        return img if rotate is None else cv2.rotate(img, rotate)

    cap = open_video()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pose_every = max(1, round(SCAN_POSE_STEP_S * fps))
    sharp: list[float] = []
    seen: list[tuple[float, float]] = []
    try:
        while cap.grab():
            ok, bgr = cap.retrieve()
            if not ok:
                sharp.append(-1.0)
                continue
            k = max(1, round(max(bgr.shape[:2]) / 1280))
            small = bgr[::k, ::k]
            if len(sharp) % pose_every == 0:
                rgb = cv2.cvtColor(upright(_resize_long(small, SCAN_POSE_EDGE)), cv2.COLOR_BGR2RGB)
                try:
                    obs = detect(rgb)
                except Exception:  # yüz noktası modeli hata verirse o an yüzsüz sayılır
                    log.debug("tarama karesinde yüz noktası hatası", exc_info=True)
                    obs = None
                if obs is not None:
                    seen.append((len(sharp) / fps, float(obs.yaw)))
            h, w = small.shape[:2]
            centre = cv2.cvtColor(small[h // 6 : h - h // 6, w // 6 : w - w // 6], cv2.COLOR_BGR2GRAY)
            sharp.append(float(cv2.Laplacian(centre, cv2.CV_32F).var()))
    finally:
        cap.release()
    if not sharp:
        raise UnsupportedFileError(f"videodan kare okunamadı: {video.name}")
    t = np.arange(len(sharp)) / fps
    faces = np.array(seen, np.float64).reshape(-1, 2)
    faces = faces[reliable_faces(faces[:, 0], faces[:, 1])]
    yaw = rough_yaw(t, faces[:, 0], faces[:, 1])
    picked = select_frames(t, yaw, np.array(sharp))
    t_scan = time.perf_counter() - t0

    out_dir = Path(out_dir)
    for name in ("images", GRAY_DIR):
        (out_dir / name).mkdir(parents=True, exist_ok=True)

    def save(bgr: np.ndarray, name: str) -> None:
        img = upright(bgr)
        quality = [cv2.IMWRITE_JPEG_QUALITY, SCAN_JPEG_QUALITY]
        cv2.imwrite(str(out_dir / "images" / name), img, quality)
        cv2.imwrite(str(out_dir / GRAY_DIR / name), contrast_gray(img), quality)

    wanted = set(picked)
    frames: list[ScanFrame] = []
    cap = open_video()
    index = 0
    try:
        with ThreadPoolExecutor(6) as pool:
            jobs: list[Future[None]] = []
            while index <= picked[-1] and cap.grab():
                if index in wanted:
                    ok, bgr = cap.retrieve()
                    if ok:
                        name = f"frame_{index:05d}.jpg"
                        near = len(faces) and np.abs(faces[:, 0] - t[index]).min() <= SCAN_POSE_STEP_S
                        frames.append(
                            ScanFrame(
                                index, float(t[index]), float(yaw[index]), bool(near), sharp[index], name
                            )
                        )
                        jobs.append(pool.submit(save, bgr.copy(), name))
                        if len(jobs) > 12:  # bellekte az sayıda 4K kare
                            jobs.pop(0).result()
                index += 1
            for job in jobs:
                job.result()
    finally:
        cap.release()

    back = [f for f in frames if yaw_gap(f.yaw, 0.0) > SCAN_BACK_YAW_DEG]
    summary: dict[str, Any] = {
        "video_frames": len(sharp),
        "video_seconds": round(len(sharp) / fps, 1),
        "selected": len(frames),
        "back": len(back),
        "faces": sum(f.face for f in frames),
        "false_faces": len(seen) - len(faces),
        "seconds": {"scan": round(t_scan, 1), "total": round(time.perf_counter() - t0, 1)},
        "frames": [asdict(f) for f in frames],
    }
    (out_dir / FRAMES_FILE).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("tarama kareleri: %s", {k: v for k, v in summary.items() if k != "frames"})
    return frames


def read_frames(work: Path) -> list[ScanFrame]:
    data = json.loads((Path(work) / FRAMES_FILE).read_text(encoding="utf-8"))
    return [ScanFrame(**f) for f in data["frames"]]
