"""MediaPipe -> FLAME gömmesinin burun ve göz noktalarını gerçek yüzlerden kalibre eder. Sahip: Ayhan.

Sorun: gömme, FLAME şablonunun sentetik çiziminde MediaPipe'ın bulduğu noktalardan (TPS) üretiliyordu. Gerçek
fotoğraflarda MediaPipe burun sırtını (6, 197, 195) ~7 mm daha yukarıya, ucu ve kanat tabanını ~5-7 mm daha
aşağıya koyuyor; sapma kişiden kişiye ±1 mm değişiyor, yani kişinin değil gömmenin hatası. Burun ince ayarı bu
farkı "düzeltmek" için burnu büküyordu.

Yöntem (her tur):
  1. Kalibrasyon kişileri (front/right45/left45, yalnız MediaPipe) geçerli gömmeyle oturtulur.
  2. Her görünümde gözlenen noktanın kamera ışını oturtulmuş yüzeye çarptırılır; çarpma üçgeni ve barycentric'i
     şablona taşınır. Çapraz görünümde uzak taraftaki noktalar (burun arkasında kalabilir) atlanır.
  3. Kişiler ve görünümler üzerinden medyan alınır; orta hat noktaları x=0'a, çiftler aynaya göre simetriklenir.
Birkaç turda gömme ile kamera/şekil birbirine oturur. Değerlendirme kişileri (fei001-010, takım) kullanılmaz.

Kullanım:
    backend/.venv/Scripts/python ml/calibrate_mp_embedding.py [--iters 3] [--out YOL.json]
Çıktı: backend/app/pipeline/flame/embedding.py içindeki CALIBRATED_TEMPLATE_TARGETS sözlüğü (stdout) ve JSON.
Yalnız sayısal çıktı; görseller açılmaz ya da yazdırılmaz (CLAUDE.md §3).
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.pipeline import landmarks
from app.pipeline.fitting import multiview_fit
from app.pipeline.flame import embedding
from app.pipeline.flame.model import load_flame_data
from app.pipeline.io import load_image

VIEWS = ("front", "right45", "left45")
# Göz köşeleri ve alt kapak. Üst kapak (159/386, 158/385, 246/466) dışarıda: göz küresi gömme yüzeyinde
# olmadığı için ışın göz aralığından geçip çukurun dibine çarpıyor (8-10 mm geride, yapay sonuç).
# Not (gömme v4, 9 Aralık): göz noktaları artık embedding.flame_eye_contour_targets'tan, FLAME'in gerçek göz
# açıklığından gelir; bu betiğin göz çıktısı gömmede kullanılmaz. Döngü oturtmanın hatasını öğreniyordu: alt
# kapak noktaları kapak kenarının ~4 mm altına düşmüştü (docs/benzerlik_plani.md, 1.8).
EYE_MP = (33, 133, 145, 153, 173, 263, 362, 374, 380, 398)
MIDLINE_MP = (9, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2)
# (kişinin sağı, kişinin solu) MediaPipe ayna çiftleri
MIRROR_PAIRS = (
    (98, 327), (129, 358), (49, 279), (79, 309), (114, 343), (122, 351), (198, 420),
    (33, 263), (133, 362), (145, 374), (153, 380), (173, 398),
)
SIDE_SKIP_M = 0.006  # çapraz görünümde |x| bundan büyük uzak taraf noktaları atlanır
MIN_SAMPLES = 20


def default_subjects(data_dir: Path) -> list[Path]:
    fei = [data_dir / f"fei{i:03d}" for i in range(11, 200)]
    axon = sorted(data_dir.glob("axon*"))
    return [d for d in (*fei, *axon) if (d / "front.jpg").is_file()]


def ray_hit(origin: np.ndarray, direction: np.ndarray, tris: np.ndarray) -> tuple[int, np.ndarray] | None:
    """Möller-Trumbore: ışının çarptığı en yakın üçgen (yerel indeks) ve barycentric (w0, w1, w2)."""
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    p = np.cross(direction[None, :], e2)
    det = (e1 * p).sum(axis=1)
    ok = np.abs(det) > 1e-12
    inv = 1.0 / np.where(ok, det, 1.0)
    s = origin[None, :] - tris[:, 0]
    u = (s * p).sum(axis=1) * inv
    q = np.cross(s, e1)
    v = (q * direction[None, :]).sum(axis=1) * inv
    t = (e2 * q).sum(axis=1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    if not hit.any():
        return None
    i = int(np.argmin(np.where(hit, t, np.inf)))
    return i, np.array([1.0 - u[i] - v[i], u[i], v[i]])


def symmetrize(targets: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    out = dict(targets)
    for m in MIDLINE_MP:
        if m in out:
            out[m] = out[m] * np.array([0.0, 1.0, 1.0])
    for r, left in MIRROR_PAIRS:
        if r in out and left in out:
            mean_l = 0.5 * (out[left] + out[r] * np.array([-1.0, 1.0, 1.0]))
            out[left] = mean_l
            out[r] = mean_l * np.array([-1.0, 1.0, 1.0])
    return out


def triangulate_rays(origins: list[np.ndarray], dirs: list[np.ndarray]) -> np.ndarray:
    """Işınlara kareler toplamı en yakın 3D nokta: sum (I - d d^T) p = sum (I - d d^T) o."""
    a = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for o, d in zip(origins, dirs, strict=True):
        d = d / np.linalg.norm(d)
        m = np.eye(3) - np.outer(d, d)
        a += m
        b += m @ o
    return np.linalg.solve(a + 1e-9 * np.eye(3), b)


def run_round(
    subjects: list[Path],
    emb: embedding.LandmarkEmbedding,
    calib: tuple[int, ...],
    targets_now: dict[int, np.ndarray],
) -> tuple[dict[int, list[np.ndarray]], dict[int, list[np.ndarray]], dict[str, list[float]]]:
    data = load_flame_data()
    faces = data.faces
    v_tmpl = data.v_template.astype(np.float64)
    outer = embedding._outer_skin_vertex_mask()
    valid_faces = np.where(outer[faces].all(axis=1) & (v_tmpl[faces, 2].mean(axis=1) > -0.04))[0]
    row_of = {int(m): i for i, m in enumerate(emb.mp_indices)}
    obl_col_set = set(embedding.OBLIQUE_COLUMELLA_MP)

    multiview_fit.load_mp_flame_embedding = lambda: emb
    samples: dict[int, list[np.ndarray]] = {m: [] for m in calib}
    obl_samples: dict[int, list[np.ndarray]] = {m: [] for m in embedding.OBLIQUE_COLUMELLA_MP}
    resid: dict[str, list[float]] = {"burun": [], "göz": []}
    for subj in subjects:
        imgs = {s: load_image(subj / f"{s}.jpg") for s in VIEWS if (subj / f"{s}.jpg").is_file()}
        obs = {s: landmarks.detect(im.rgb) for s, im in imgs.items()}
        if obs.get("front") is None or sum(o is not None for o in obs.values()) < 2:
            continue
        try:
            fit = multiview_fit.fit_multiview(imgs, observations=obs, video_frames=[])
        except Exception as exc:  # noqa: BLE001
            print(f"  {subj.name}: oturtma hatası {exc}", flush=True)
            continue
        v_fit = fit.vertices.astype(np.float64)
        tris = v_fit[faces[valid_faces]]
        obl_rays: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {
            m: ([], []) for m in embedding.OBLIQUE_COLUMELLA_MP
        }
        for cam in fit.cameras:
            ob = obs.get(cam["view"])
            if ob is None or ob.source != "mediapipe":
                continue
            is_obl = embedding.is_oblique_observation(ob)
            emb_v = emb.for_view(oblique=is_obl)
            K, R, t = (np.asarray(cam[k], dtype=np.float64) for k in ("K", "R", "t"))
            center = -R.T @ t.reshape(3)
            k_inv = np.linalg.inv(K)
            for m in calib:
                x_side = float(targets_now[m][0])
                if (ob.yaw > 15.0 and x_side > SIDE_SKIP_M) or (ob.yaw < -15.0 and x_side < -SIDE_SKIP_M):
                    continue
                # Kalıntı (mm): gömme noktasının izdüşümü ile gözlem farkı
                r = row_of[m]
                p3 = emb_v.bary_coords[r] @ v_fit[faces[emb_v.face_indices[r]]]
                c = R @ p3 + t.reshape(3)
                px = (K @ c)[:2] / c[2]
                ppm = K[0, 0] / c[2] / 1000.0
                resid["burun" if m in embedding.NOSE_MP_SET else "göz"].append(
                    float(np.linalg.norm(px - ob.landmarks_px[m]) / ppm)
                )
                d = R.T @ (k_inv @ np.array([ob.landmarks_px[m][0], ob.landmarks_px[m][1], 1.0]))
                d_unit = d / np.linalg.norm(d)
                if is_obl and m in obl_col_set:
                    obl_rays[m][0].append(center)
                    obl_rays[m][1].append(d_unit)
                    continue  # ince kolumellayı sıyıran çapraz ışın uzak yanağa çarpar; ön hedefe karıştırma
                hit = ray_hit(center, d_unit, tris)
                if hit is None:
                    continue
                fi, bary = hit
                samples[m].append(bary @ v_tmpl[faces[valid_faces[fi]]])
        for m, (os_, ds_) in obl_rays.items():
            if len(os_) >= 2:
                p_st = triangulate_rays(os_, ds_)
                vi = int(np.argmin(np.linalg.norm(v_fit - p_st[None, :], axis=1)))
                obl_samples[m].append(v_tmpl[vi] + (p_st - v_fit[vi]))
    return samples, obl_samples, resid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "dev")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="yalnız ilk N kişi (hızlı deneme)")
    ap.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--from-current", action="store_true", help="mevcut kalibre hedeflerden başla (TPS yerine)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.ERROR)
    subjects = default_subjects(args.data)
    if args.limit:
        subjects = subjects[: args.limit]
    heldout = {f"fei{i:03d}" for i in range(1, 11)}
    assert all(s.name not in heldout and not s.name.startswith("kisi") for s in subjects)
    print(f"kalibrasyon kişisi: {len(subjects)}", flush=True)
    landmarks.warmup()

    mp_idx, targets = embedding.template_targets(calibrated=args.from_current, oblique=False)
    _, obl_init = embedding.template_targets(calibrated=args.from_current, oblique=True)
    calib = tuple(int(m) for m in mp_idx if int(m) in embedding.NOSE_MP_SET or int(m) in EYE_MP)
    tmap = {int(m): targets[i].copy() for i, m in enumerate(mp_idx)}
    omap = {int(m): obl_init[i].copy() for i, m in enumerate(mp_idx)}
    start = {m: tmap[m].copy() for m in calib}

    for it in range(args.iters + 1):
        t0 = time.perf_counter()
        emb = embedding.embedding_from_targets(
            mp_idx,
            np.stack([tmap[int(m)] for m in mp_idx]),
            oblique_targets=np.stack([omap[int(m)] for m in mp_idx]),
        )
        samples, obl_samples, resid = run_round(subjects, emb, calib, tmap)
        print(
            f"tur {it}: kalıntı ort burun {np.mean(resid['burun']):.2f} mm, göz {np.mean(resid['göz']):.2f} mm "
            f"({time.perf_counter() - t0:.0f} sn)",
            flush=True,
        )
        if it == args.iters:
            break
        new = {m: np.median(np.asarray(s), axis=0) for m, s in samples.items() if len(s) >= args.min_samples}
        new = symmetrize(new)
        new_obl = symmetrize(
            {m: np.median(np.asarray(s), axis=0) for m, s in obl_samples.items() if len(s) >= args.min_samples}
        )
        moves = {m: 1000 * float(np.linalg.norm(new[m] - tmap[m])) for m in new}
        print(
            f"  güncellenen {len(new)}/{len(calib)} ön + {len(new_obl)} çapraz nokta, "
            f"kayma ort {np.mean(list(moves.values())):.2f} mm, en çok {max(moves.values()):.2f} mm",
            flush=True,
        )
        tmap.update(new)
        for m in calib:
            if m not in embedding.OBLIQUE_COLUMELLA_MP and m in new:
                omap[m] = tmap[m].copy()
        omap.update(new_obl)

    print("\nşablondaki toplam kayma (mm, x y z):")
    for m in calib:
        d = 1000 * (tmap[m] - start[m])
        print(f"  {m:4d} {d[0]:+6.1f} {d[1]:+6.1f} {d[2]:+6.1f}")
    print("\nCALIBRATED_TEMPLATE_TARGETS: dict[int, tuple[float, float, float]] = {")
    for m in calib:
        x, y, z = (round(float(c), 5) for c in tmap[m])
        print(f"    {m}: ({x}, {y}, {z}),")
    print("}")
    print("\nCALIBRATED_OBLIQUE_TARGETS: dict[int, tuple[float, float, float]] = {")
    for m in embedding.OBLIQUE_COLUMELLA_MP:
        x, y, z = (round(float(c), 5) for c in omap[m])
        print(f"    {m}: ({x}, {y}, {z}),")
    print("}")
    if args.out:
        args.out.write_text(
            json.dumps(
                {
                    "front": {str(m): [float(c) for c in tmap[m]] for m in calib},
                    "oblique": {str(m): [float(c) for c in omap[m]] for m in embedding.OBLIQUE_COLUMELLA_MP},
                },
                indent=1,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
