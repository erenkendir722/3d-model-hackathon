"""Anıl'ın FLAME şablon paketi ve data/dev (FEI + AxonData) aktarımı, yaw doğrulaması. Sahip: Ayhan (ml/).

Kullanım (repo kökünden):
    backend/.venv/Scripts/python ml/prepare_anil_and_dev_data.py                 # ikisi de, tüm kişiler
    backend/.venv/Scripts/python ml/prepare_anil_and_dev_data.py --only anil     # resmi FLAME gelince yenile
    backend/.venv/Scripts/python ml/prepare_anil_and_dev_data.py --only dev --max-fei 30 --max-axon 5

Kaynak: hazırlık klasörü (`--prep-root`; varsayılan $BURUN_PREP_ROOT, yoksa ~/Desktop/rhinoplasty-3d-sim).

data/dev düzeni (benchmark yalnız front/right45/left45/right90/left90 + video.mp4 okur):
    data/dev/fei<id>/{front,right22,right45,right67,right90,left22,left45,left67,left90}.jpg
    data/dev/axon<nn>/{front,right45,left45}.jpg + video.mp4 (baş çevirme) + video_zoom.mp4
    Axon'da ±12° kare bulunamayan kişilerde yalnız front.jpg + videolar vardır (açılar videodan seçilir).
    Hangi klasörün hangi kaynaktan geldiği: data/dev/_kaynaklar.json.
"right" = kamera kişinin sağında, yaw + (docs/conventions.md).

Yüz görselleri ekrana ya da asistana açılmaz; yalnız sayısal yaw istatistikleri yazdırılır (CLAUDE.md §3).
Ağırlıklar (`assets/weights/`) bu betikle taşınmaz; README'deki adımla elle konur.
"""

import argparse
import io
import itertools
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.pipeline import export, landmarks
from app.pipeline.flame.embedding import build_nose_regions_proposal, load_mp_flame_embedding
from app.pipeline.flame.model import load_flame_data
from app.pipeline.io import load_image

DEFAULT_PREP_ROOT = Path(os.environ.get("BURUN_PREP_ROOT") or Path.home() / "Desktop" / "rhinoplasty-3d-sim")
DEV_ROOT = REPO_ROOT / "data" / "dev"
SOURCES_JSON = DEV_ROOT / "_kaynaklar.json"
BIWI_ROOT = REPO_ROOT / "data" / "biwi"  # data/dev dışında: benchmark data/dev altındaki her klasörü kişi sayar
BIWI_LABELS_URL = "https://huggingface.co/HoyerChou/DirectMHP/resolve/main/BIWI_test.json"
OFFICIAL_FLAME = "flame2023_Open.pkl"

# FEI dosya adı -> data/dev slot adı (adlar kameraya göreyse; kişiye göreyse sağ/sol çevrilir)
FEI_SLOTS = {
    "front_0": "front",
    "right_22": "right22",
    "right_45": "right45",
    "right_67": "right67",
    "right_90_profile": "right90",
    "left_22": "left22",
    "left_45": "left45",
    "left_67": "left67",
    "left_90_profile": "left90",
}
FEI_VERIFY_ORDER = ("left90", "left67", "left45", "left22", "front", "right22", "right45", "right67", "right90")
AXON_MIN_SIDE_YAW = 12.0  # 45° slotuna konacak karenin en küçük |yaw| değeri


def export_anil_package() -> None:
    print("\n[anil] FLAME şablon GLB, nokta gömmesi ve burun bölgeleri paketi üretiliyor...", flush=True)
    flame = load_flame_data()
    print(f"  -> FLAME kaynağı: {flame.source_name}", flush=True)
    if flame.source_name != OFFICIAL_FLAME:
        print(f"  [UYARI] Resmi {OFFICIAL_FLAME} değil; bu paket sunumda kullanılmaz (PLAN.md riskler).", flush=True)
    v = flame.v_template
    f = flame.faces

    # Ortografik ön UV + nötr kil dokusu: Anıl'ın HeadViewer ve RegionPicker aracına hazır GLB
    u = np.clip(0.5 + v[:, 0] * 3.2, 0.0, 1.0)
    v_uv = np.clip(0.5 - v[:, 1] * 3.2, 0.0, 1.0)
    uvs = np.column_stack([u, v_uv]).astype(np.float32)

    clay = Image.new("RGB", (256, 256), color=(216, 186, 168))
    buf = io.BytesIO()
    clay.save(buf, format="JPEG", quality=92)

    mesh = export.MeshData(
        vertices=v,
        faces=f,
        uvs=uvs,
        vertex_map=np.arange(len(v), dtype=np.int64),
        normals=export.vertex_normals(v, f),
    )

    glb_out = REPO_ROOT / "data" / "runtime" / "flame_template.glb"
    glb_out.parent.mkdir(parents=True, exist_ok=True)
    export.write_glb(glb_out, mesh, buf.getvalue())
    print(f"  [OK] FLAME şablon GLB: {glb_out} ({glb_out.stat().st_size / 1e3:.1f} KB)", flush=True)

    proposal = build_nose_regions_proposal()
    prop_out = REPO_ROOT / "ml" / "anil_flame_regions_proposal.json"
    prop_out.write_text(json.dumps(proposal, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [OK] Burun landmark ve bölge önerisi: {prop_out}", flush=True)

    print("  -> Önerilen anatomik vertex indeksleri ve koordinatları (mm):", flush=True)
    for name, vidx in proposal["landmarks"].items():
        xyz_mm = v[vidx] * 1000.0
        print(f"     {name:20s}: vertex={vidx:4d}  xyz_mm=({xyz_mm[0]:+6.1f}, {xyz_mm[1]:+6.1f}, {xyz_mm[2]:+6.1f})")

    emb = load_mp_flame_embedding()
    print(f"  [OK] MediaPipe -> FLAME gömmesi doğrulandı ({len(emb.mp_indices)} nokta).", flush=True)


def _detect_yaw(path: Path) -> float | None:
    obs = landmarks.detect(load_image(path).rgb)
    return None if obs is None else float(obs.yaw)


def _swap_side(slot: str) -> str:
    if slot.startswith("right"):
        return "left" + slot[len("right") :]
    if slot.startswith("left"):
        return "right" + slot[len("left") :]
    return slot


def migrate_fei(prep_data: Path, max_fei: int, sources: dict[str, str]) -> None:
    fei_src = prep_data / "01_verified_multi_angle"
    if not fei_src.is_dir():
        print(f"  [ATLANDI] FEI kaynağı yok: {fei_src}", flush=True)
        return
    persons = sorted(fei_src.glob("person_*"))

    # Sağ/sol adlandırmasını ilk 5 kişide ölçülen yaw işaretiyle doğrula
    probe: dict[str, list[float]] = {"right_45": [], "left_45": []}
    for pdir in persons[:5]:
        for key, vals in probe.items():
            fp = pdir / f"{key}.jpg"
            yaw = _detect_yaw(fp) if fp.is_file() else None
            if yaw is not None:
                vals.append(yaw)
    mean_r45 = float(np.mean(probe["right_45"])) if probe["right_45"] else 45.0
    mean_l45 = float(np.mean(probe["left_45"])) if probe["left_45"] else -45.0
    swap = mean_r45 < 0 < mean_l45
    verdict = "adlar kişiye göre, sözleşmeye çevriliyor" if swap else "adlar sözleşmeyle uyumlu"
    print(f"  -> Ham FEI yaw: right_45 ort={mean_r45:+.1f}°, left_45 ort={mean_l45:+.1f}° ({verdict})", flush=True)
    slot_map = {k: (_swap_side(s) if swap else s) for k, s in FEI_SLOTS.items()}

    chosen = persons if max_fei <= 0 else persons[:max_fei]
    n_files = 0
    for pdir in chosen:
        pid = pdir.name.replace("person_", "fei")
        out_p = DEV_ROOT / pid
        out_p.mkdir(parents=True, exist_ok=True)
        for src_stem, dst_slot in slot_map.items():
            src = pdir / f"{src_stem}.jpg"
            if src.is_file():
                shutil.copy2(src, out_p / f"{dst_slot}.jpg")
                n_files += 1
        sources[pid] = f"FEI {pdir.name}"
    print(f"  [OK] FEI: {len(chosen)} kişi, {n_files} fotoğraf -> data/dev/fei*", flush=True)


def verify_fei_yaw() -> None:
    """data/dev/fei* üzerinde slot başına yaw dağılımı (WRONG_POSE eşikleri için)."""
    found: dict[str, list[float]] = {s: [] for s in FEI_VERIFY_ORDER}
    tried = dict.fromkeys(FEI_VERIFY_ORDER, 0)
    people = sorted(p for p in DEV_ROOT.glob("fei*") if p.is_dir())
    for pdir in people:
        for slot in FEI_VERIFY_ORDER:
            fp = pdir / f"{slot}.jpg"
            if fp.is_file():
                tried[slot] += 1
                yaw = _detect_yaw(fp)
                if yaw is not None:
                    found[slot].append(yaw)

    print(f"  [DOĞRULAMA] data/dev/fei* ({len(people)} kişi) MediaPipe yaw (°):", flush=True)
    print("     slot      bulunan        ort    std    min    max", flush=True)
    means = []
    for slot in FEI_VERIFY_ORDER:
        vals = np.asarray(found[slot], dtype=float)
        if vals.size:
            means.append(float(vals.mean()))
            print(
                f"     {slot:8s} {vals.size:4d}/{tried[slot]:<4d} {vals.mean():+7.1f} {vals.std():6.1f} "
                f"{vals.min():+6.1f} {vals.max():+6.1f}",
                flush=True,
            )
        else:
            print(f"     {slot:8s} {0:4d}/{tried[slot]:<4d}   (MediaPipe yüz bulamadı)", flush=True)
    monotonic = all(a < b for a, b in itertools.pairwise(means))
    print(f"  -> Bulunan slotların ortalaması soldan sağa artıyor mu: {'evet' if monotonic else 'HAYIR'}", flush=True)


def migrate_axon(prep_data: Path, max_axon: int, sources: dict[str, str]) -> None:
    axon_src = prep_data / "02_verified_phone_videos"
    if not axon_src.is_dir():
        print(f"  [ATLANDI] AxonData kaynağı yok: {axon_src}", flush=True)
        return

    # (kullanıcı klasörü, videolar, [(yaw, kare)], iki yanda da ±12° kare var mı)
    users: list[tuple[Path, list[Path], list[tuple[float, Path]], bool]] = []
    for udir in sorted(axon_src.glob("user_*")):  # eski sürümle aynı sıra: axon01..05 numaraları korunur
        vids = sorted((udir / "videos").glob("*.mp4")) if (udir / "videos").is_dir() else []
        if not vids:
            continue
        obs_list: list[tuple[float, Path]] = []
        for fc in udir.rglob("*.jpg"):
            yaw = _detect_yaw(fc)
            if yaw is not None:
                obs_list.append((yaw, fc))
        yaws = [o[0] for o in obs_list]
        has_sides = len(obs_list) >= 3 and max(yaws) >= AXON_MIN_SIDE_YAW and min(yaws) <= -AXON_MIN_SIDE_YAW
        users.append((udir, vids, obs_list, has_sides))

    # Önce iki yanı olanlar (eski numaralar), sonra yalnız front + video olanlar
    ordered = [u for u in users if u[3]] + [u for u in users if not u[3]]
    if max_axon > 0:
        ordered = ordered[:max_axon]
    for idx, (udir, vids, obs_list, has_sides) in enumerate(ordered, start=1):
        out_a = DEV_ROOT / f"axon{idx:02d}"
        out_a.mkdir(parents=True, exist_ok=True)
        head_turn = next((v for v in vids if "turn" in v.name.lower()), vids[0])
        shutil.copy2(head_turn, out_a / "video.mp4")
        for other in vids:
            if other != head_turn:
                shutil.copy2(other, out_a / other.name)

        notes = []
        if obs_list:
            front = min(obs_list, key=lambda o: abs(o[0]))
            shutil.copy2(front[1], out_a / "front.jpg")
            notes.append(f"front {front[0]:+.1f}°")
        if has_sides:
            right = max(obs_list, key=lambda o: o[0])
            left = min(obs_list, key=lambda o: o[0])
            shutil.copy2(right[1], out_a / "right45.jpg")
            shutil.copy2(left[1], out_a / "left45.jpg")
            notes += [f"right45 {right[0]:+.1f}°", f"left45 {left[0]:+.1f}°"]
        else:
            notes.append(f"±{AXON_MIN_SIDE_YAW:.0f}° kare yok: açılar videodan")
        sources[out_a.name] = f"AxonData {udir.name} ({', '.join(notes)}; videolar: {len(vids)})"

    n_full = sum(1 for u in ordered if u[3])
    print(
        f"  [OK] AxonData: {len(ordered)} kişi -> data/dev/axon* "
        f"({n_full} tam: front+45'ler+video, {len(ordered) - n_full} yalnız front+video)",
        flush=True,
    )


def prepare_biwi(prep_data: Path, n_probe: int = 300) -> None:
    """BIWI test karelerini data/biwi/'ye alır; etiket varsa açıları sözleşmeye çevirip labels.csv yazar.

    DirectMHP etiketinin açı sırası ve işareti belgelenmemiş: ikisi de örnek karelerde MediaPipe ile
    3x3 korelasyondan belirlenir (en yüksek |r| eşleşir, r'nin işareti yönü verir).
    """
    print("\n[biwi] BIWI baş pozu kareleri ve etiketleri hazırlanıyor...", flush=True)
    src = prep_data / "05_verified_biwi_head_pose" / "BIWI_test"
    frames_dir = BIWI_ROOT / "BIWI_test"
    if src.is_dir():
        frames_dir.mkdir(parents=True, exist_ok=True)
        n_new = 0
        for png in sorted(src.glob("*.png")):
            if not (frames_dir / png.name).is_file():
                shutil.copy2(png, frames_dir / png.name)
                n_new += 1
        print(f"  [OK] Kareler: {sum(1 for _ in frames_dir.glob('*.png'))} ({n_new} yeni) -> {frames_dir}", flush=True)

    labels_json = BIWI_ROOT / "labels" / "BIWI_test.json"
    if not labels_json.is_file():
        print(f"  [ATLANDI] Etiket yok. İndir: {BIWI_LABELS_URL} -> {labels_json}", flush=True)
        return
    labels = json.loads(labels_json.read_text(encoding="utf-8"))
    names = sorted(n for n in labels if (frames_dir / n).is_file())

    gt_rows, mp_rows = [], []
    for name in names[:: max(1, len(names) // n_probe)]:
        obs = landmarks.detect(load_image(frames_dir / name).rgb)
        if obs is not None:
            gt_rows.append(labels[name]["pose"][:3])
            mp_rows.append((obs.yaw, obs.pitch, obs.roll))
    gt, mp_ang = np.asarray(gt_rows, dtype=float), np.asarray(mp_rows, dtype=float)
    corr = np.corrcoef(mp_ang.T, gt.T)[:3, 3:]  # satır: MediaPipe yaw/pitch/roll, sütun: etiket pose[0..2]
    print(f"  -> {len(gt)} örnek karede MediaPipe x etiket korelasyonu (satır yaw/pitch/roll):", flush=True)
    for axis, row in zip(("yaw", "pitch", "roll"), corr, strict=True):
        print(f"     {axis:5s} " + "  ".join(f"pose[{j}] r={r:+.2f}" for j, r in enumerate(row)), flush=True)

    mapping = {axis: int(np.argmax(np.abs(corr[i]))) for i, axis in enumerate(("yaw", "pitch", "roll"))}
    signs = {axis: float(np.sign(corr[i, mapping[axis]]) or 1.0) for i, axis in enumerate(("yaw", "pitch", "roll"))}
    if len(set(mapping.values())) != 3:
        print(f"  [UYARI] Açı eşlemesi belirsiz ({mapping}); labels.csv yazılmadı.", flush=True)
        return

    yaw_gt = signs["yaw"] * gt[:, mapping["yaw"]]
    slope, intercept = np.polyfit(yaw_gt, mp_ang[:, 0], 1)
    print(
        f"  -> Eşleme {mapping}, işaret {signs}. MediaPipe yaw ≈ {slope:.2f} x gerçek yaw {intercept:+.1f}° "
        f"(MAE {np.mean(np.abs(mp_ang[:, 0] - yaw_gt)):.1f}°)",
        flush=True,
    )

    lines = ["file,seq,yaw_deg,pitch_deg,roll_deg"]
    for name in names:
        pose = labels[name]["pose"]
        y, p, r = (signs[a] * float(pose[mapping[a]]) for a in ("yaw", "pitch", "roll"))
        lines.append(f"{name},{name.split('_')[0]},{y:.2f},{p:.2f},{r:.2f}")
    (BIWI_ROOT / "labels.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  [OK] {len(names)} kare -> {BIWI_ROOT / 'labels.csv'} (açılar docs/conventions.md sözleşmesinde)", flush=True)


def migrate_and_verify_dev_set(prep_data: Path, max_fei: int = 0, max_axon: int = 0) -> None:
    print(f"\n[dev] FEI ve AxonData data/dev/ düzenine aktarılıyor (kaynak: {prep_data})...", flush=True)
    DEV_ROOT.mkdir(parents=True, exist_ok=True)
    sources: dict[str, str] = {}
    if SOURCES_JSON.is_file():
        sources.update(json.loads(SOURCES_JSON.read_text(encoding="utf-8")))

    migrate_fei(prep_data, max_fei, sources)
    verify_fei_yaw()
    migrate_axon(prep_data, max_axon, sources)

    SOURCES_JSON.write_text(json.dumps(dict(sorted(sources.items())), ensure_ascii=False, indent=2), "utf-8")
    print(f"  [OK] Kaynak eşlemesi: {SOURCES_JSON} ({len(sources)} klasör)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Anıl'ın FLAME paketi ve data/dev aktarımı")
    parser.add_argument("--only", choices=("anil", "dev", "biwi", "all"), default="all")
    parser.add_argument("--prep-root", type=Path, default=DEFAULT_PREP_ROOT, help="Hazırlık klasörü kökü")
    parser.add_argument("--max-fei", type=int, default=0, help="Aktarılacak FEI kişi sayısı (0 = hepsi)")
    parser.add_argument("--max-axon", type=int, default=0, help="Aktarılacak AxonData kişi sayısı (0 = hepsi)")
    args = parser.parse_args()

    if args.only in ("anil", "all"):
        export_anil_package()
    if args.only in ("dev", "all"):
        migrate_and_verify_dev_set(args.prep_root / "data", args.max_fei, args.max_axon)
    if args.only in ("biwi", "all"):
        prepare_biwi(args.prep_root / "data")


if __name__ == "__main__":
    main()
