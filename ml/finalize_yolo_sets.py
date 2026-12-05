"""YOLO-seg veri seti kurucusu (7 sınıf): CelebAMask-HQ -> Ultralytics segment biçimi. Sahip: Ayhan.

`assets/weights/best_seg.pt` (YOLO26s-seg, 512 px, Ultralytics platformunda 80 epoch) bu betiğin ürettiği
setle eğitildi. Hazırlık klasöründen (`rhinoplasty-3d-sim/scripts/`) taşındı; eşikler ve bölme kuralı aynı.

Sınıf eşlemesi (CelebAMask-HQ `id2label.json`, HF `v-xchen-v/celebamask_hq`):
    0 skin       <- 4 skin (yalnız yüz derisi)
    1 nose       <- 10 nose
    2 eyebrow    <- 5 l_brow, 6 r_brow
    3 eye        <- 7 l_eye, 8 r_eye
    4 lip        <- 11 u_lip, 12 l_lip, 13 mouth (ağız içi dahil)
    5 hair_hat   <- 1 hair, 2 hat
    6 eyeglasses <- 9 eye_g
    Eşlenmeyenler arka plandır: 3 ear_r (küpe), 14 cloth, 15 neck, 16 neck_l (kolye), 17 l_ear, 18 r_ear.
    Yani modelin `skin` sınıfı kulağı ve boynu KAPSAMAZ.

Girdi : <prep-root>/data/raw/celebamask_hq/train-00000-of-00006.parquet (HF shard 0)
Çıktı : <prep-root>/data/03_yolo_seg_skin_nose/{images,labels}/{train,val} + dataset.yaml (repo dışında)

Eski sürümdeki WFLW tabanlı pose kurucusu ve YOLO11 eğitim betiği yazıcısı bilerek taşınmadı. Pose seti
`build_rhinoplasty_18kpt_pose.py` ile üretiliyor; eski fonksiyon aynı klasörü farklı bir 18 nokta tanımıyla
(`human_face_nose`) ezerdi. Eğitim Ultralytics platformunda yapıldı.

Kullanım:
    backend/.venv/Scripts/python ml/finalize_yolo_sets.py [--prep-root YOL]
    Varsayılan kök: $BURUN_PREP_ROOT, yoksa ~/Desktop/rhinoplasty-3d-sim

Veri yüz görüntüsü içerir: çıktı repo dışında kalır, görseller asistana gösterilmez (CLAUDE.md §3).
Lisans: CelebAMask-HQ yalnız ticari olmayan araştırma içindir (✖).
"""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np

DEFAULT_PREP_ROOT = Path(os.environ.get("BURUN_PREP_ROOT") or Path.home() / "Desktop" / "rhinoplasty-3d-sim")
SEG_DIR_NAME = "03_yolo_seg_skin_nose"

SEG_NAMES = ("skin", "nose", "eyebrow", "eye", "lip", "hair_hat", "eyeglasses")
# YOLO sınıf kimliği -> CelebAMask-HQ etiket kimlikleri
SEG_GROUPS: dict[int, list[int]] = {
    0: [4],
    1: [10],
    2: [5, 6],
    3: [7, 8],
    4: [11, 12, 13],
    5: [1, 2],
    6: [9],
}
CELEBA_SKIN, CELEBA_EYE_G, CELEBA_NOSE = 4, 9, 10

MAX_NO_GLASSES = 2200       # gözlüksüz örnek tavanı; gözlüklü net örneklerin hepsi alınır
VAL_EVERY = 7               # her 7. kabul edilen örnek doğrulamaya


def seg_yaml_names() -> str:
    """dataset.yaml / HUB yaml'ı için `names:` bloğu."""
    return "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(SEG_NAMES))


def mask_to_polys(bin_mask: np.ndarray, cls_id: int) -> list[str]:
    """İkili maskeyi YOLO-seg poligon satırlarına çevirir (normalize koordinat)."""
    import cv2

    h, w = bin_mask.shape[:2]
    cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for cnt in cnts:
        if cv2.contourArea(cnt) < 35.0 or len(cnt) < 4:
            continue
        approx = cv2.approxPolyDP(cnt, 0.0025 * cv2.arcLength(cnt, True), True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        pts = " ".join(f"{np.clip(x / w, 0.0, 1.0):.5f} {np.clip(y / h, 0.0, 1.0):.5f}" for x, y in approx)
        lines.append(f"{cls_id} {pts}")
    return lines


def build_seg_dataset(data_root: Path, out_root: Path | None = None) -> tuple[int, int]:
    """CelebAMask-HQ shard 0'dan 7 sınıflı YOLO-seg setini kurar; (toplam, gözlüklü) döndürür.

    `out_root` verilmezse `data_root/03_yolo_seg_skin_nose`. Klasör varsa önce silinir.
    """
    import cv2
    import pyarrow.parquet as pq

    pq_path = data_root / "raw" / "celebamask_hq" / "train-00000-of-00006.parquet"
    if not pq_path.is_file():
        raise FileNotFoundError(f"CelebAMask-HQ parquet bulunamadı: {pq_path}")

    out_root = out_root or data_root / SEG_DIR_NAME
    if out_root.exists():
        shutil.rmtree(out_root)
    for sp in ("train", "val"):
        (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    passed = 0
    glasses_count = 0
    for batch in pq.ParquetFile(pq_path).iter_batches(batch_size=128):
        cols = batch.to_pydict()
        imgs, masks = cols["image"], cols.get("label") or cols.get("mask")
        for img_rec, mask_rec in zip(imgs, masks, strict=False):
            bgr = cv2.imdecode(np.frombuffer(img_rec["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            mask = cv2.imdecode(np.frombuffer(mask_rec["bytes"], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if mask is None:
                continue
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            if mask.shape[:2] != bgr.shape[:2]:
                mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

            has_glasses = bool(np.sum(mask == CELEBA_EYE_G) > 120)
            sharp = float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            if not has_glasses and (sharp < 45.0 or passed - glasses_count >= MAX_NO_GLASSES):
                continue
            if has_glasses and sharp < 25.0:
                continue

            total_px = float(mask.shape[0] * mask.shape[1])
            if np.sum(mask == CELEBA_NOSE) / total_px < 0.005 or np.sum(mask == CELEBA_SKIN) / total_px < 0.06:
                continue

            lines: list[str] = []
            for cid, sids in SEG_GROUPS.items():
                lines.extend(mask_to_polys(np.isin(mask, sids).astype(np.uint8) * 255, cid))
            if len(lines) < 3:
                continue

            passed += 1
            glasses_count += int(has_glasses)
            split = "val" if passed % VAL_EVERY == 0 else "train"
            stem = f"face_seg_{passed:05d}"
            cv2.imwrite(str(out_root / "images" / split / f"{stem}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 93])
            (out_root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    yaml_text = f"path: {out_root.as_posix()}\ntrain: images/train\nval: images/val\n{seg_yaml_names()}"
    (out_root / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    return passed, glasses_count


def main() -> None:
    parser = argparse.ArgumentParser(description="CelebAMask-HQ -> 7 sınıflı YOLO-seg veri seti")
    parser.add_argument("--prep-root", type=Path, default=DEFAULT_PREP_ROOT, help="Hazırlık klasörü kökü")
    parser.add_argument("--out-root", type=Path, default=None, help="Çıktı klasörü (varsayılan: kök altında)")
    args = parser.parse_args()

    data_root = args.prep_root / "data"
    out_root = args.out_root or data_root / SEG_DIR_NAME
    print(f"YOLO-seg (7 sınıf) veri seti kuruluyor: {out_root}", flush=True)
    passed, glasses = build_seg_dataset(data_root, out_root)
    print(f"[OK] {passed} yüz ({glasses} gözlüklü) hazır.", flush=True)


if __name__ == "__main__":
    main()
