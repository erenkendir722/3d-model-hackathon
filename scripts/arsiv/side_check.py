"""YALNIZ SAYI: yan kafa texel'leri (öbür görünümlerin görmediği) profil fotoğrafında hangi sınıfa düşüyor?"""
import pickle, sys
import numpy as np
sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")
from app.pipeline import orchestrator as orc
from app.pipeline.export import vertex_normals
from app.pipeline.segmentation import segment
from app.pipeline.texture.projection import (Camera, Visibility, texel_surface, view_weights, flame_ear_region,
    texture_foreground, foreground_mask_weight, FLAME_HEAD_VERTEX_COUNT)
ctx, _, _ = pickle.loads(open("fit_cache.pkl", "rb").read())
v, f = ctx.vertices, ctx.faces
atlas = orc._atlas_for(v, f); r = atlas.raster(1024)
n = vertex_normals(v, f)
pts, tn = texel_surface(v, f, n, r.tri_id, r.bary)
head = (f[r.tri_id] < FLAME_HEAD_VERTEX_COUNT).all(axis=1)
vis = Visibility(v, f)
ear = flame_ear_region(pts)
photos = {c["view"]: Camera.from_dict(c) for c in ctx.cameras if not c["view"].startswith("video_")}
others = np.zeros(len(pts), np.float32)
for name in ("front", "right45", "left45"):
    cam = photos[name]; img = orc._view_image(ctx, name)
    m = segment(img, use_yolo=False)
    w, _ = view_weights(pts, tn, cam, vis, fg_weight=foreground_mask_weight(texture_foreground(m)))
    others += w
unseen = head & (others < 0.03)
print(f"baş texel {head.sum()}, öbür görünümlerin görmediği (w<0,03) %{100*unseen.sum()/head.sum():.1f}")
for name in ("right90", "left90"):
    cam = photos[name]; img = orc._view_image(ctx, name)
    m = segment(img, use_yolo=False)
    w, px = view_weights(pts, tn, cam, vis)
    side = unseen & (w > 0) & (ear < 0.5)
    xi = np.clip(np.round(px[side, 0]).astype(int), 0, cam.width - 1); yi = np.clip(np.round(px[side, 1]).astype(int), 0, cam.height - 1)
    hair = m.hair[yi, xi]; fs = m.face_skin[yi, xi]; bs = m.body_skin[yi, xi] if m.body_skin is not None else np.zeros_like(hair)
    pers = m.person[yi, xi]
    cl = pers & ~(hair | fs | bs)
    y = pts[side, 1]; z = pts[side, 2]
    print(f"{name}: görmediğimiz yan/arka texel {side.sum()} → saç %{100*hair.mean():.0f}, yüz derisi %{100*fs.mean():.0f}, "
          f"vücut derisi %{100*bs.mean():.0f}, kıyafet/diğer %{100*cl.mean():.0f}, arka plan %{100*(~pers).mean():.0f}")
    for lo, hi in ((-0.12, -0.06), (-0.06, -0.02), (-0.02, 0.02), (0.02, 0.06), (0.06, 0.12)):
        s = (y >= lo) & (y < hi)
        if s.sum() > 50:
            print(f"    y {1000*lo:+.0f}..{1000*hi:+.0f} mm: n={s.sum():5d} saç %{100*hair[s].mean():3.0f} deri %{100*(fs|bs)[s].mean():3.0f} kıyafet %{100*cl[s].mean():3.0f} arka plan %{100*(~pers[s]).mean():3.0f}")
