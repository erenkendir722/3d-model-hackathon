"""YALNIZ SAYI: kulak arkası/yan kafa texel'lerinin ağırlık dağılımı ve renk kaynağı (yalnız ön + 45° fotoğraflar)."""
import pickle, sys
import numpy as np, cv2
sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")
from app.pipeline import orchestrator as orc
from app.pipeline.export import vertex_normals
from app.pipeline.segmentation import segment
from app.pipeline.texture.blending import sample
from app.pipeline.texture.projection import (Camera, Visibility, texel_surface, view_weights, flame_ear_region,
    texture_foreground, foreground_mask_weight, clothes_fade, FLAME_HEAD_VERTEX_COUNT)
ctx, _, _ = pickle.loads(open("fit_cache.pkl", "rb").read())
v, f = ctx.vertices, ctx.faces
r = orc._atlas_for(v, f).raster(1024)
n = vertex_normals(v, f)
pts, tn = texel_surface(v, f, n, r.tri_id, r.bary)
vis = Visibility(v, f)
x, y, z = pts.T
head = (f[r.tri_id] < FLAME_HEAD_VERTEX_COUNT).all(axis=1)
ear = flame_ear_region(pts)
side = head & (np.abs(x) > 0.045) & (z < 0.005) & (z > -0.08) & (y > -0.06) & (y < 0.08) & (ear < 0.3)
photos = {c["view"]: Camera.from_dict(c) for c in ctx.cameras if not c["view"].startswith("video_")}
wsum = np.zeros(len(pts), np.float32); acc = np.zeros((len(pts), 3), np.float32)
for name in ("front", "right45", "left45"):
    cam = photos[name]; img = orc._view_image(ctx, name); m = segment(img, use_yolo=False)
    fg = texture_foreground(m); fw = foreground_mask_weight(fg) * clothes_fade(m.person, fg)
    w, px = view_weights(pts, tn, cam, vis, fg_weight=fw)
    s = w > 0
    acc[s] += sample(img, px[s]) * w[s, None]; wsum += w
col = np.zeros_like(acc); c = wsum > 1e-6; col[c] = acc[c] / wsum[c, None]
def lstar(rgb):
    c = np.clip(rgb / 255.0, 0, 1); lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    Y = lin @ np.array([0.2126, 0.7152, 0.0722]); return np.where(Y > 0.008856, 116 * np.cbrt(Y) - 16, 903.3 * Y)
L = lstar(col)
print(f"yan kafa (kulak hariç) texel: {side.sum()}")
for lab, s in (("w = 0 (hiç görülmüyor)", side & (wsum <= 1e-6)), ("0 < w < 0,01", side & (wsum > 1e-6) & (wsum < 0.01)),
               ("0,01 ≤ w < 0,05", side & (wsum >= 0.01) & (wsum < 0.05)), ("w ≥ 0,05", side & (wsum >= 0.05))):
    if s.sum():
        extra = f", L* p10/p50/p90 {np.percentile(L[s],10):4.1f}/{np.median(L[s]):4.1f}/{np.percentile(L[s],90):4.1f}" if (wsum[s] > 1e-6).any() else ""
        print(f"  {lab:24} %{100*s.sum()/side.sum():5.1f}  y medyan {1000*np.median(y[s]):+5.0f} mm, z medyan {1000*np.median(z[s]):+5.0f} mm{extra}")
