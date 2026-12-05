"""YOLO-pose veri seti kurucusu: 18 burun/yüz noktası, MediaPipe'tan damıtma. Sahip: Ayhan.

`assets/weights/best_pose.pt` (YOLO26s-pose, 512 px, Ultralytics platformunda 90 epoch, sınıf adı
`human_rhinoplasty_18kpt`) bu betiğin ürettiği setle eğitildi. Hazırlık klasöründen taşındı; mantık aynı.

Kaynaklar (hepsi gerçek kişi, çok açılı): AFLW2000-3D + FEI (9 açı) + AxonData telefon kareleri.
Etiket: MediaPipe Face Landmarker'ın 478 noktasından seçilen 18 nokta. Tablo: `ml/README.md`.

Girdi : <prep-root>/data/raw/aflw2000_3d/extracted/**.jpg
        <prep-root>/data/01_verified_multi_angle/**.jpg      (FEI)
        <prep-root>/data/02_verified_phone_videos/**.jpg     (AxonData)
Çıktı : <prep-root>/data/04_yolo_pose_nose_18kpt/{images,labels}/{train,val} + dataset.yaml
        <prep-root>/data/00_KALITE_KONTROL_GORSELLERI/04_yolo_pose_burun_keypointleri/ (bindirme kartları)

Sızıntı uyarısı: FEI ve AxonData kişileri `data/dev/` altında da var ve bölme kare sırasıyla yapılıyor
(her 6. kare val). Aynı kişinin kareleri hem train hem val'e düşer; val metrikleri iyimserdir ve bu
kişilerle ölçülen YOLO-pose başarısı geçerli sayılmaz.

Kullanım:
    backend/.venv/Scripts/python ml/build_rhinoplasty_18kpt_pose.py [--prep-root YOL] [--face-task YOL]

Görseller asistana gösterilmez (CLAUDE.md §3). Lisans: AFLW2000-3D ve FEI ticari değildir (✖).
"""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREP_ROOT = Path(os.environ.get("BURUN_PREP_ROOT") or Path.home() / "Desktop" / "rhinoplasty-3d-sim")
POSE_DIR_NAME = "04_yolo_pose_nose_18kpt"
POSE_CLASS_NAME = "human_rhinoplasty_18kpt"

# 18 nokta -> MediaPipe indeksi. "Sol/sağ" görüntüye göredir (görüntü solu = kişinin sağı).
#  0 nasion 168 | 1 rhinion 6 | 2 orta sırt 197 | 3 supratip 195 | 4 pronasale 4 | 5 infratip 1
#  6 subnasale 2 | 7-8 kanat tabanı 98/327 | 9-10 kanat kavisi 129/358 | 11-12 burun deliği 79/309
# 13-14 göz dış köşesi 33/263 | 15-16 dudak köşesi 61/291 | 17 menton 152
RHINO_18_MP_IDXS = [168, 6, 197, 195, 4, 1, 2, 98, 327, 129, 358, 79, 309, 33, 263, 61, 291, 152]
FLIP_IDX_18 = [0, 1, 2, 3, 4, 5, 6, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 17]
VAL_EVERY = 6


def pose_yaml_body() -> str:
    """dataset.yaml / HUB yaml'ının `kpt_shape`, `flip_idx` ve `names` kısmı."""
    return f"kpt_shape: [18, 3]\nflip_idx: {FLIP_IDX_18}\nnames:\n  0: {POSE_CLASS_NAME}\n"


def _default_face_task(prep_root: Path) -> Path:
    """Seti üreten model dosyası öncelikli; yoksa reponun MediaPipe modeli."""
    prep_task = prep_root / "models" / "mediapipe" / "face_landmarker.task"
    return prep_task if prep_task.is_file() else REPO_ROOT / "assets" / "mediapipe" / "face_landmarker.task"


def _draw_overlay(bgr: np.ndarray, pts18: np.ndarray, yaw_deg: float) -> np.ndarray:
    import cv2

    vis = bgr.copy()
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]:  # burun sırtı
        cv2.line(vis, tuple(pts18[a].astype(int)), tuple(pts18[b].astype(int)), (0, 255, 0), 2)
    for a, b in [(9, 7), (7, 11), (11, 6), (6, 12), (12, 8), (8, 10)]:  # kanat ve delik kemeri
        cv2.line(vis, tuple(pts18[a].astype(int)), tuple(pts18[b].astype(int)), (0, 220, 255), 2)
    for ki, (kx, ky) in enumerate(pts18):
        col = (0, 255, 0) if ki <= 12 else (255, 140, 0)
        cv2.circle(vis, (int(np.rint(kx)), int(np.rint(ky))), 4, col, -1)
    cv2.putText(vis, f"yaw={yaw_deg:+.0f}deg", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return vis


def build_pose_dataset(data_root: Path, face_task: Path, out_root: Path | None = None) -> tuple[int, int]:
    """18 noktalı YOLO-pose setini kurar; (toplam, |yaw| >= 22° kare sayısı) döndürür.

    `out_root` verilmezse `data_root/04_yolo_pose_nose_18kpt`. Klasör varsa önce silinir; bindirme kartları
    `out_root`'un yanındaki `00_KALITE_KONTROL_GORSELLERI/` altına yazılır.
    """
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    out_root = out_root or data_root / POSE_DIR_NAME
    ov_dir = out_root.parent / "00_KALITE_KONTROL_GORSELLERI" / "04_yolo_pose_burun_keypointleri"
    if out_root.exists():
        shutil.rmtree(out_root)
    ov_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val"):
        (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(face_task)),
        output_facial_transformation_matrixes=True,
        num_faces=1,
        min_face_detection_confidence=0.45,
        min_face_presence_confidence=0.45,
    )
    detector = mp_vision.FaceLandmarker.create_from_options(opts)

    sources: list[Path] = []
    sources.extend(sorted((data_root / "raw" / "aflw2000_3d" / "extracted").rglob("*.jpg")))
    sources.extend(sorted((data_root / "01_verified_multi_angle").rglob("*.jpg")))
    sources.extend(sorted((data_root / "02_verified_phone_videos").rglob("*.jpg")))
    print(f"Taranacak kare: {len(sources)}", flush=True)

    passed = 0
    wide_views = 0
    overlays = 0
    try:
        for src_path in sources:
            bgr = cv2.imread(str(src_path))
            if bgr is None or bgr.size == 0 or float(bgr.std()) < 18.0:
                continue
            h, w = bgr.shape[:2]
            if min(h, w) < 180:
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not res.face_landmarks:
                continue

            all_xy = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], dtype=np.float32)
            pts18 = all_xy[RHINO_18_MP_IDXS]

            yaw_deg = 0.0
            if res.facial_transformation_matrixes:
                mat4 = np.asarray(res.facial_transformation_matrixes[0])
                yaw_deg = float(np.rad2deg(np.arctan2(mat4[0, 2], mat4[2, 2])))
            if abs(yaw_deg) >= 22.0:
                wide_views += 1

            x1 = float(np.clip(all_xy[:, 0].min() - 0.08 * w, 0.0, w - 1))
            y1 = float(np.clip(all_xy[:, 1].min() - 0.12 * h, 0.0, h - 1))
            x2 = float(np.clip(all_xy[:, 0].max() + 0.08 * w, 1.0, w))
            y2 = float(np.clip(all_xy[:, 1].max() + 0.08 * h, 1.0, h))
            if (x2 - x1) < 55 or (y2 - y1) < 55:
                continue

            cx, cy = ((x1 + x2) * 0.5) / w, ((y1 + y2) * 0.5) / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            kpt_strs = [
                f"{np.clip(kx / w, 0.0, 1.0):.5f} {np.clip(ky / h, 0.0, 1.0):.5f} "
                f"{2 if (0 <= kx <= w and 0 <= ky <= h) else 1}"
                for kx, ky in pts18
            ]

            passed += 1
            split = "val" if passed % VAL_EVERY == 0 else "train"
            stem = f"rhino_pose_{passed:05d}"
            cv2.imwrite(str(out_root / "images" / split / f"{stem}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            (out_root / "labels" / split / f"{stem}.txt").write_text(
                f"0 {cx:.5f} {cy:.5f} {bw:.5f} {bh:.5f} " + " ".join(kpt_strs), encoding="utf-8"
            )

            if overlays < 24 and (abs(yaw_deg) >= 28.0 or overlays < 8):
                overlays += 1
                cv2.imwrite(
                    str(ov_dir / f"qc_rhino_pose_{overlays:02d}_yaw{int(abs(yaw_deg))}.jpg"),
                    _draw_overlay(bgr, pts18, yaw_deg),
                )
    finally:
        detector.close()

    yaml_text = f"path: {out_root.as_posix()}\ntrain: images/train\nval: images/val\n{pose_yaml_body()}"
    (out_root / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    return passed, wide_views


def main() -> None:
    parser = argparse.ArgumentParser(description="18 noktalı burun YOLO-pose veri seti (MediaPipe damıtma)")
    parser.add_argument("--prep-root", type=Path, default=DEFAULT_PREP_ROOT, help="Hazırlık klasörü kökü")
    parser.add_argument("--face-task", type=Path, default=None, help="MediaPipe face_landmarker.task yolu")
    parser.add_argument("--out-root", type=Path, default=None, help="Çıktı klasörü (varsayılan: kök altında)")
    args = parser.parse_args()

    face_task = args.face_task or _default_face_task(args.prep_root)
    data_root = args.prep_root / "data"
    out_root = args.out_root or data_root / POSE_DIR_NAME
    print(f"YOLO-pose (18 nokta) veri seti kuruluyor: {out_root}", flush=True)
    passed, wide = build_pose_dataset(data_root, face_task, out_root)
    print(f"[OK] {passed} kare ({wide} çapraz/profil) hazır.", flush=True)


if __name__ == "__main__":
    main()
