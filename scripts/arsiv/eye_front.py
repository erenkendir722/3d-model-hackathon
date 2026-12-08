"""YALNIZ SAYI: GLB'yi kanonik önden (+Z) çizer; görünen göz küresi piksellerinin L* dağılımı ve sklera benzeri oran."""
import json, sys
from pathlib import Path
import numpy as np
import open3d as o3d
sys.path.insert(0, "/private/tmp/claude-501/s/505830042782/scratchpad")
from photo_consistency import load_glb
def lstar(rgb):
    c = np.clip(rgb / 255.0, 0, 1); lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    Y = lin @ np.array([0.2126, 0.7152, 0.0722]); return np.where(Y > 0.008856, 116 * np.cbrt(Y) - 16, 903.3 * Y)
for out in sys.argv[1:]:
    pos, uv, idx, tex = load_glb(Path(out) / "model.glb")
    vmap = np.asarray(json.loads((Path(out) / "metadata.json").read_text())["vertex_map"])
    eye_tri = (vmap[idx] >= 3931).all(axis=1)
    eye_c = pos[vmap >= 3931].mean(axis=0)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(pos.astype(np.float32)), o3d.core.Tensor(idx.astype(np.uint32)))
    W, H, f = 800, 400, 3000.0
    ys, xs = np.mgrid[0:H, 0:W]
    d = np.stack([(xs.ravel() - W / 2) / f, -(ys.ravel() - H / 2) / f, -np.ones(H * W)], axis=1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o = np.array([0.0, eye_c[1], 0.6])
    ans = scene.cast_rays(o3d.core.Tensor(np.hstack([np.broadcast_to(o, d.shape), d]).astype(np.float32)))
    prim = ans["primitive_ids"].numpy(); hit = prim != scene.INVALID_ID
    sel = np.flatnonzero(hit)[eye_tri[prim[hit]]]
    tri = idx[prim[sel]]; b = ans["primitive_uvs"].numpy()[sel]
    u = uv[tri[:, 0]] * (1 - b[:, :1] - b[:, 1:]) + uv[tri[:, 1]] * b[:, :1] + uv[tri[:, 2]] * b[:, 1:]
    th, tw = tex.shape[:2]
    col = tex[np.clip((u[:, 1] * th).astype(int), 0, th - 1), np.clip((u[:, 0] * tw).astype(int), 0, tw - 1)].astype(np.float32)
    L = lstar(col)
    import cv2
    lab = cv2.cvtColor(np.ascontiguousarray(col.reshape(-1, 1, 3).astype(np.uint8)), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    chroma = np.hypot(lab[:, 1] - 128, lab[:, 2] - 128)
    rows = sel // W
    top = rows < np.percentile(rows, 35)
    print(f"{out.split('/')[-2]}: görünen göz küresi {len(sel)} px, L* p25/p50/p75 {np.percentile(L,25):.1f}/{np.median(L):.1f}/{np.percentile(L,75):.1f}, "
          f"sklera benzeri (L*>62) %{100*(L>62).mean():.0f}; üst %35'lik bant: L* medyan {np.median(L[top]):.1f}, sklera benzeri %{100*(L[top]>62).mean():.0f}; üst bant renk doygunluğu (C*) medyan {np.median(chroma[top]):.1f}, tüm küre {np.median(chroma):.1f}")
