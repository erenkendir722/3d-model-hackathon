"""YALNIZ SAYI: önden (kanonik +Z) görünen göz küresi texel'lerinin ne kadarı fotoğraftan, ne kadarı dolgudan."""
import pickle, sys
import numpy as np
sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")
from app.pipeline import orchestrator as orc
from app.pipeline.export import vertex_normals
from app.pipeline.texture import _flame_texel_regions, _apply_region_validity
from app.pipeline.texture.projection import (Camera, Visibility, texel_surface, view_weights, flame_front_lock,
    FLAME_HEAD_VERTEX_COUNT)
ctx, _, _ = pickle.loads(open("fit_cache.pkl", "rb").read())
v, f = ctx.vertices, ctx.faces
atlas = orc._atlas_for(v, f); r = atlas.raster(3072)
n = vertex_normals(v, f)
pts, tn = texel_surface(v, f, n, r.tri_id, r.bary)
vis = Visibility(v, f)
reg = _flame_texel_regions(v, f, n, r, pts, vis)
cams = [Camera.from_dict(c) for c in ctx.cameras if not c["view"].startswith("video_")]
views = [(c, orc._view_image(ctx, c.view)) for c in cams]
eye_masks = orc._eye_aperture_masks(ctx, views) or {}
lock = flame_front_lock(pts)
wsum = np.zeros(len(pts), np.float32)
for cam, img in views:
    if cam.view in ("right90", "left90"): continue
    w, px = view_weights(pts, tn, cam, vis, front_lock=lock)
    w = _apply_region_validity(w, px, cam, reg, eye_masks.get(cam.view))
    wsum += w
covered = wsum > 1e-6
# kanonik ön kamera: +Z'de 0,6 m, göz hizası
eye_c = pts[reg.eyeball].mean(axis=0)
cpos = np.array([0.0, eye_c[1], 0.6])
to_c = cpos[None] - pts; d = np.linalg.norm(to_c, axis=1); dirs = to_c / d[:, None]
ndv = (tn * dirs).sum(1)
cand = reg.eyeball & (ndv > 0.2)
seen = np.zeros(len(pts), bool)
idx = np.flatnonzero(cand)
seen[idx] = vis.visible(pts[idx], tn[idx], cpos)
vis_eye = seen & reg.eyeball
for side, sel in (("sağ göz (x<0)", pts[:, 0] < 0), ("sol göz (x>0)", pts[:, 0] > 0)):
    m = vis_eye & sel
    c = pts[m].mean(axis=0)
    up = m & (pts[:, 1] > c[1]); lo = m & (pts[:, 1] <= c[1])
    print(f"{side}: önden görünen küre texel {m.sum()}, fotoğraftan %{100*(m & covered).sum()/max(m.sum(),1):.0f} "
          f"| üst yarı fotoğraftan %{100*(up & covered).sum()/max(up.sum(),1):.0f}, alt yarı %{100*(lo & covered).sum()/max(lo.sum(),1):.0f}")
    ys = pts[m, 1]; ysc = pts[m & covered, 1]
    print(f"   görünen küre y aralığı {1000*ys.min():.1f}..{1000*ys.max():.1f} mm, fotoğraftan gelen {1000*ysc.min():.1f}..{1000*ysc.max():.1f} mm")

import io
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/private/tmp/claude-501/s/505830042782/scratchpad")
from photo_consistency import load_glb
def lstar(rgb):
    c = np.clip(rgb / 255.0, 0, 1); lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    Y = lin @ np.array([0.2126, 0.7152, 0.0722]); return np.where(Y > 0.008856, 116 * np.cbrt(Y) - 16, 903.3 * Y)
rows, cols = np.divmod(r.texel_index, 3072)
lid = reg.eye_skin & seen if False else None
for out in sys.argv[1:]:
    tex = load_glb(Path(out) / "model.glb")[3].astype(np.float32)
    L = lstar(tex[rows, cols])
    filled = vis_eye & ~covered
    photo = vis_eye & covered
    print(f"{out.split('/')[-2]}: önden görünen küre — fotoğraftan gelen L* medyan {np.median(L[photo]):.1f}, "
          f"açıklık dışı (dolgu) L* medyan {np.median(L[filled]):.1f} (p90 {np.percentile(L[filled], 90):.1f})")
