"""Ultralytics platformu için .zip paketleyici ve doğrulayıcı. Sahip: Ayhan.

`finalize_yolo_sets.py` (seg) ve `build_rhinoplasty_18kpt_pose.py` (pose) çıktılarını platformun beklediği
düzende paketler: kökte `<ad>.yaml` + `images/{train,val}` + `labels/{train,val}`. Sınıf adları ve
`flip_idx` iki kurucu betikten okunur; yaml'lar tek kaynaktan gelir. Hazırlık klasöründen taşındı.

Çıktı : <prep-root>/ULTRALYTICS_HUB_ZIP_PAKETLERI/{1_skin_nose_glasses_seg,2_rhinoplasty_nose_18kpt_pose}.zip

Kullanım:
    backend/.venv/Scripts/python ml/package_and_verify_hub_zips.py [--prep-root YOL] [--out-dir YOL]
        [--skip-verify]

Takım ve test fotoğrafları platforma yüklenmez; paketlerde yalnız kamuya açık araştırma setleri var.
"""

import argparse
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from build_rhinoplasty_18kpt_pose import POSE_DIR_NAME, pose_yaml_body
from finalize_yolo_sets import SEG_DIR_NAME, seg_yaml_names

DEFAULT_PREP_ROOT = Path(os.environ.get("BURUN_PREP_ROOT") or Path.home() / "Desktop" / "rhinoplasty-3d-sim")
SEG_ZIP_NAME = "1_skin_nose_glasses_seg"
POSE_ZIP_NAME = "2_rhinoplasty_nose_18kpt_pose"


def create_hub_zip(src_dir: Path, out_dir: Path, dataset_name: str, yaml_body: str) -> Path:
    """`src_dir` altındaki görüntü ve etiketleri platform düzeninde zip'ler."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Veri seti klasörü yok: {src_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{dataset_name}.zip"
    zip_path.unlink(missing_ok=True)

    file_count = 0
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(f"{dataset_name}.yaml", yaml_body, compress_type=zipfile.ZIP_DEFLATED)
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            folder = src_dir / sub
            if not folder.exists():
                continue
            # JPEG zaten sıkışık: saklanır; etiket metinleri sıkıştırılır
            comp = zipfile.ZIP_DEFLATED if sub.startswith("labels") else zipfile.ZIP_STORED
            for fpath in sorted(folder.iterdir()):
                if fpath.is_file():
                    zf.write(fpath, arcname=f"{sub}/{fpath.name}", compress_type=comp)
                    file_count += 1

    print(f"[OK] {zip_path.name}: {zip_path.stat().st_size / 1e6:.1f} MB, {file_count} dosya", flush=True)
    return zip_path


def verify_with_ultralytics(zip_path: Path, task: str) -> bool:
    """Ultralytics'in kendi veri seti denetimini geçici klasörde çalıştırır."""
    try:
        from ultralytics.hub import check_dataset
    except ImportError:
        print("  [ATLANDI] ultralytics.hub.check_dataset bulunamadı", flush=True)
        return False

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_zip = Path(tmpdir) / zip_path.name
        shutil.copy2(zip_path, tmp_zip)
        old_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)  # açılan dosyalar proje klasörüne düşmesin
            check_dataset(str(tmp_zip), task=task)
        finally:
            os.chdir(old_cwd)
    print(f"  [DOĞRULANDI] {zip_path.name} (task={task})", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO-seg ve YOLO-pose setlerini Ultralytics zip'ine paketler")
    parser.add_argument("--prep-root", type=Path, default=DEFAULT_PREP_ROOT, help="Hazırlık klasörü kökü")
    parser.add_argument("--out-dir", type=Path, default=None, help="Zip klasörü (varsayılan: kök altında)")
    parser.add_argument("--skip-verify", action="store_true", help="Ultralytics denetimini çalıştırma")
    args = parser.parse_args()

    data_root = args.prep_root / "data"
    out_dir = args.out_dir or args.prep_root / "ULTRALYTICS_HUB_ZIP_PAKETLERI"
    split_yaml = "train: images/train\nval: images/val\n"

    z_seg = create_hub_zip(data_root / SEG_DIR_NAME, out_dir, SEG_ZIP_NAME, split_yaml + seg_yaml_names())
    z_pose = create_hub_zip(data_root / POSE_DIR_NAME, out_dir, POSE_ZIP_NAME, split_yaml + pose_yaml_body())

    if not args.skip_verify:
        verify_with_ultralytics(z_seg, task="segment")
        verify_with_ultralytics(z_pose, task="pose")
    print(f"Paketler: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
