"""YALNIZ SAYI. Bir işin girdileriyle oturtmayı süreç içinde çalıştırır ve görünüm başına hizalama ölçer.
Kullanım: diag.py <iş klasörü> [--refit]   (oturtma sonucu fit_cache.pkl'de saklanır)

Çıktı:
  - görünüm başına nokta izdüşüm hatası (bölge bölge: kontur, göz, kaş, burun, dudak), px ve yüz köşegeni %
  - görünüm başına silüet: mesh'in arka plana taşan oranı, yüz derisinin mesh dışında kalan oranı
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

WT = "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend"
sys.path.insert(0, WT)
CACHE = Path("/private/tmp/claude-501/s/505830042782/scratchpad/fit_cache.pkl")

BROWS = (70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276)
LIPS = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415)
NOSE = (1, 2, 4, 5, 6, 19, 94, 97, 98, 99, 129, 168, 195, 197, 326, 327, 328, 358, 48, 278, 64, 294,
        115, 344, 220, 440, 45, 275, 51, 281, 3, 248, 236, 456, 79, 309, 166, 392, 238, 458, 20, 250)


def run_fit(job: Path):
    from app.pipeline import orchestrator as orc
    inp = job / "inputs"
    photos = {p.stem: p for p in inp.iterdir() if p.stem in ("front", "right45", "left45", "right90", "left90")}
    video = next((p for p in inp.iterdir() if p.stem == "video"), None)
    ctx = orc.Context(inputs=orc.JobInputs(photos=photos, video=video))
    t = time.perf_counter()
    orc._stage_io(ctx)
    orc._run_landmarks(ctx)
    orc._run_fitting(ctx)
    fit_vertices = ctx.vertices.copy()
    fit_cams = [dict(c) for c in ctx.cameras]
    orc._run_nose_refine(ctx)
    print(f"oturtma+ince ayar {time.perf_counter() - t:.1f} sn")
    return ctx, fit_vertices, fit_cams


def main(job: Path, refit: bool) -> None:
    import logging
    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
    if CACHE.exists() and not refit:
        ctx, fit_vertices, fit_cams = pickle.loads(CACHE.read_bytes())
    else:
        ctx, fit_vertices, fit_cams = run_fit(job)
        CACHE.write_bytes(pickle.dumps((ctx, fit_vertices, fit_cams)))
    from app.pipeline import landmarks
    from app.pipeline.flame.embedding import CONTOUR_MP_SET, is_oblique_observation, load_mp_flame_embedding
    from app.pipeline.orchestrator import _view_image
    from app.pipeline.segmentation import segment
    from app.pipeline.texture import off_front_deg
    from app.pipeline.texture.projection import MP_EYE_CONTOURS, Camera, project

    emb = load_mp_flame_embedding()
    mp_idx = np.asarray(emb.mp_indices)
    groups = {
        "kontur": np.isin(mp_idx, list(CONTOUR_MP_SET)),
        "göz": np.isin(mp_idx, [i for c in MP_EYE_CONTOURS for i in c]),
        "kaş": np.isin(mp_idx, BROWS),
        "burun": np.isin(mp_idx, NOSE),
        "dudak": np.isin(mp_idx, LIPS),
    }
    groups["diğer"] = ~np.any(list(groups.values()), axis=0)
    all_cams = {c["view"]: c for c in ctx.fit.all_cameras.values()}
    print(f"tahmini görünümler: {ctx.fit.estimated_views}; ölçek {ctx.fit.scale_factor:.3f}")
    print(f"{'görünüm':9} {'kaynak':9} {'mp_yaw':>6} {'kam°':>5} {'f':>6} | {'hata px (ort) tüm/kontur/göz/kaş/burun/dudak/diğer':>52} | {'%köşegen':>8}")
    obs_by_view = {}
    for name, cam_d in all_cams.items():
        cam = Camera.from_dict(cam_d)
        img = _view_image(ctx, name)
        ob = ctx.observations.get(name) if not name.startswith("video_") else landmarks.detect(img)
        obs_by_view[name] = ob
        if ob is None:
            print(f"{name:9} gözlem yok, kam° {off_front_deg(cam):5.1f}")
            continue
        obl = is_oblique_observation(ob)
        pts = emb.evaluate_numpy(ctx.vertices, ctx.faces, oblique=obl)
        px, _ = project(pts, cam)
        tgt = ob.landmarks_px[mp_idx]
        valid = np.isfinite(tgt).all(axis=1)
        if ob.valid is not None:
            valid &= ob.valid[mp_idx]
        # görünürlük: kamera yönüne bakan noktalar (yaklaşık)
        err = np.linalg.norm(px - np.nan_to_num(tgt), axis=1)
        x1, y1, x2, y2 = ob.face_bbox
        diag = float(np.hypot(x2 - x1, y2 - y1))
        cells = []
        for g in ["tüm", *groups]:
            sel = valid if g == "tüm" else valid & groups[g]
            cells.append(f"{err[sel].mean():5.1f}" if sel.any() else "  -  ")
        tot = err[valid].mean() if valid.any() else float("nan")
        print(f"{name:9} {ob.source:9} {ob.yaw:6.1f} {off_front_deg(cam):5.1f} {cam.K[0, 0]:6.0f} | {' '.join(cells):>52} | {100 * tot / max(diag, 1):7.2f}%")

    # silüet: piksel başına ışın
    import open3d as o3d
    head = np.arange(len(ctx.vertices)) < 3931
    tri_head = head[ctx.faces].all(axis=1)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(ctx.vertices.astype(np.float32)), o3d.core.Tensor(ctx.faces.astype(np.uint32)))
    print(f"\n{'görünüm':9} {'mesh→arkaplan %':>15} {'mesh→kıyafet %':>14} {'yüz derisi mesh dışı %':>22} {'saç mesh dışı %':>15} {'mesh px':>8}")
    for name, cam_d in all_cams.items():
        cam = Camera.from_dict(cam_d)
        img = _view_image(ctx, name)
        if img is None:
            continue
        h, w = img.shape[:2]
        ys, xs = np.mgrid[0:h, 0:w]
        pix = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(h * w)], axis=1)
        d_cam = pix @ np.linalg.inv(cam.K).T
        d_world = d_cam @ cam.R  # R^T d
        d_world /= np.linalg.norm(d_world, axis=1, keepdims=True)
        o = np.broadcast_to(cam.center, d_world.shape)
        rays = o3d.core.Tensor(np.hstack([o, d_world]).astype(np.float32))
        ans = scene.cast_rays(rays)
        prim = ans["primitive_ids"].numpy().reshape(h, w)
        hit = prim != scene.INVALID_ID
        hit_head = hit.copy()
        hit_head[hit] = tri_head[prim[hit]]
        m = segment(img, use_yolo=False)
        clothes = m.person & ~(m.hair | m.face_skin | (m.body_skin if m.body_skin is not None else False))
        n = max(int(hit_head.sum()), 1)
        print(f"{name:9} {100 * (hit_head & ~m.person).sum() / n:15.1f} {100 * (hit_head & clothes).sum() / n:14.1f} "
              f"{100 * (m.face_skin & ~hit).sum() / max(m.face_skin.sum(), 1):22.1f} {100 * (m.hair & ~hit).sum() / max(m.hair.sum(), 1):15.1f} {n:8d}")


main(Path(sys.argv[1]), "--refit" in sys.argv)
