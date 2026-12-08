"""YALNIZ SAYI: dolgu görünümlerinin (profil) katkısı bölge bölge ve getirdiği L*."""
import pickle, sys
import numpy as np, cv2
sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")
from app.pipeline import orchestrator as orc
from app.pipeline.export import vertex_normals
from app.pipeline.segmentation import segment
from app.pipeline.texture import FILL_ONLY_SOFT_WEIGHT
from app.pipeline.texture.blending import sample
from app.pipeline.texture.projection import (Camera, Visibility, texel_surface, view_weights, flame_ear_region,
    texture_foreground, foreground_mask_weight, clothes_fade, FLAME_HEAD_VERTEX_COUNT)
ctx, _, _ = pickle.loads(open("fit_cache.pkl", "rb").read())
v, f = ctx.vertices, ctx.faces
r = orc._atlas_for(v, f).raster(1024)
n = vertex_normals(v, f)
pts, tn = texel_surface(v, f, n, r.tri_id, r.bary)
vis = Visibility(v, f)
photos = {c["view"]: Camera.from_dict(c) for c in ctx.cameras if not c["view"].startswith("video_")}
others = np.zeros(len(pts), np.float32)
for name in ("front", "right45", "left45"):
    cam = photos[name]; m = segment(orc._view_image(ctx, name), use_yolo=False)
    fg = texture_foreground(m); fw = foreground_mask_weight(fg) * clothes_fade(m.person, fg)
    w, _ = view_weights(pts, tn, cam, vis, fg_weight=fw); others += w
free = np.clip(1 - others / FILL_ONLY_SOFT_WEIGHT, 0, 1)
x, y, z = pts.T
for name in ("right90", "left90"):
    cam = photos[name]; img = orc._view_image(ctx, name); m = segment(img, use_yolo=False)
    w, px = view_weights(pts, tn, cam, vis, fg_weight=foreground_mask_weight(m.hair))
    w = w * free
    sel = w > 0
    rgb = sample(img, px[sel])
    print("   örnek RGB ortalama", rgb.mean(axis=0).round(1), "görüntü", img.dtype, img.shape, "px aralığı", px[sel].min(axis=0).round(0), px[sel].max(axis=0).round(0))
    lab = cv2.cvtColor(np.ascontiguousarray(rgb.reshape(-1, 1, 3).astype(np.uint8)), cv2.COLOR_RGB2LAB)
    L = lab[:, 0, 0].astype(np.float32) * 100 / 255
    ys, zs = y[sel], z[sel]
    print(f"{name}: dolgu texel {sel.sum()} (baş+boyun), L* medyan {np.median(L):.1f}")
    for lab, s in (("boyun y<-0.07", ys < -0.07), ("kulak hizası -0.07..0.02", (ys >= -0.07) & (ys < 0.02)),
                   ("kulak üstü 0.02..0.08", (ys >= 0.02) & (ys < 0.08)), ("tepe y>0.08", ys >= 0.08)):
        if s.sum():
            print(f"    {lab:26} n={s.sum():6d} z medyan {1000*np.median(zs[s]):+6.1f} mm, L* p10/p50/p90 {np.percentile(L[s],10):5.1f}/{np.median(L[s]):5.1f}/{np.percentile(L[s],90):5.1f}")
