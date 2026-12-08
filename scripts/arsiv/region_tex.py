"""YALNIZ SAYI: GLB dokusunda bölge bölge L* dağılımı (vertex UV'lerinde örnek). Kullanım: region_tex.py <outputs>..."""
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, "/private/tmp/claude-501/s/505830042782/scratchpad")
from photo_consistency import load_glb

def regions(p):
    sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")
    from app.pipeline.texture.projection import flame_ear_region
    ear = flame_ear_region(p.astype(np.float32))
    x, y, z = p[:, 0], p[:, 1], p[:, 2]; ax = np.abs(x)
    return {
        "LEKE: yan kafa, kulak hariç": (ax > 0.045) & (z < 0.005) & (z > -0.08) & (y > -0.06) & (y < 0.08) & (ear < 0.3),
        "  leke alt (y<0)": (ax > 0.045) & (z < 0.005) & (z > -0.08) & (y > -0.06) & (y < 0.0) & (ear < 0.3),
        "  leke üst (y>0)": (ax > 0.045) & (z < 0.005) & (z > -0.08) & (y >= 0.0) & (y < 0.08) & (ear < 0.3),
        "kulak": ear > 0.5,
        "kulak arkası/yan saç": (ax > 0.055) & (y > -0.045) & (y < 0.07) & (z < -0.005) & (z > -0.075),
        "kulak üstü şakak": (ax > 0.05) & (y > 0.035) & (y < 0.075) & (z > -0.03) & (z < 0.03),
        "boyun alt (y<-0.10)": (y < -0.10) & (z > -0.02),
        "boyun orta": (y < -0.07) & (y >= -0.10) & (z > 0.0),
        "göz küresi üst": None,
    }

for out in sys.argv[1:]:
    pos, uv, idx, tex = load_glb(Path(out) / "model.glb")
    lab = cv2.cvtColor(tex, cv2.COLOR_RGB2LAB).astype(np.float32); L = lab[..., 0] * 100 / 255
    h, w = L.shape
    # her üçgende 6 nokta örnekle (barycentric) → yoğun örnekleme
    bs = np.array([[1/3,1/3,1/3],[0.6,0.2,0.2],[0.2,0.6,0.2],[0.2,0.2,0.6],[0.45,0.45,0.1],[0.1,0.45,0.45]], np.float32)
    P = np.einsum("bk,tkd->tbd", bs, pos[idx]).reshape(-1, 3)
    U = np.einsum("bk,tkd->tbd", bs, uv[idx]).reshape(-1, 2)
    li = L[np.clip((U[:, 1] * h).astype(int), 0, h - 1), np.clip((U[:, 0] * w).astype(int), 0, w - 1)]
    print(f"== {out.split('/')[-2] if out.endswith('outputs') else out.split('/')[-1]}")
    for name, m in regions(P).items():
        if m is None:
            # göz küresi: FLAME vertex 3931+ (GLB vertex_map yoksa konumdan): göz kutusunda en öndeki küre
            continue
        v = li[m]
        q = np.percentile(v, [10, 50, 90])
        dark = (v < np.median(v) - 20).mean() * 100
        print(f"  {name:22} n={m.sum():6d}  L* p10/p50/p90 = {q[0]:5.1f}/{q[1]:5.1f}/{q[2]:5.1f}   koyu aykırı %{dark:4.1f}")
