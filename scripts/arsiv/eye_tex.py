"""YALNIZ SAYI: göz küresinin ön yüzünde üst kapak / orta / alt bant L* (GLB dokusundan)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/private/tmp/claude-501/s/505830042782/scratchpad")
from photo_consistency import load_glb
def lstar(rgb):
    c = np.clip(rgb / 255.0, 0, 1); lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    Y = lin @ np.array([0.2126, 0.7152, 0.0722]); return np.where(Y > 0.008856, 116 * np.cbrt(Y) - 16, 903.3 * Y)
for out in sys.argv[1:]:
    pos, uv, idx, tex = load_glb(Path(out) / "model.glb")
    vmap = np.asarray(json.loads((Path(out) / "metadata.json").read_text())["vertex_map"])
    h, w = tex.shape[:2]
    # üçgen içi yoğun örnek
    bs = np.random.default_rng(0).dirichlet([1, 1, 1], 24).astype(np.float32)
    eye_tri = (vmap[idx] >= 3931).all(axis=1)
    P = np.einsum("bk,tkd->tbd", bs, pos[idx[eye_tri]]).reshape(-1, 3)
    U = np.einsum("bk,tkd->tbd", bs, uv[idx[eye_tri]]).reshape(-1, 2)
    col = tex[np.clip((U[:, 1] * h).astype(int), 0, h - 1), np.clip((U[:, 0] * w).astype(int), 0, w - 1)].astype(np.float32)
    L = lstar(col)
    print(f"== {out.split('/')[-2]}")
    for side, sel in (("sağ göz", P[:, 0] < 0), ("sol göz", P[:, 0] > 0)):
        c = P[sel].mean(0); r = np.linalg.norm(P[sel] - c, axis=1).max()
        rel = (P - c) / r
        front = sel & (rel[:, 2] > 0.55)
        bands = {"üst (kapak altı)": front & (rel[:, 1] > 0.30), "orta (iris)": front & (np.abs(rel[:, 1]) <= 0.30),
                 "alt": front & (rel[:, 1] < -0.30)}
        print("  " + side + ": " + ", ".join(f"{k} L* {np.median(L[m]):4.1f}" for k, m in bands.items() if m.sum() > 20))
