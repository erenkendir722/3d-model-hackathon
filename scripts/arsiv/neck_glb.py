"""YALNIZ SAYI: GLB'nin kendi UV'siyle boyun yüzeyinden örnek alır; L* dağılımı ve koyu leke oranı."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from photo_consistency import load_glb

def lstar(rgb):
    c = rgb / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    yy = lin @ np.array([0.2126, 0.7152, 0.0722])
    return np.where(yy > 0.008856, 116 * np.cbrt(yy) - 16, 903.3 * yy)

rng = np.random.default_rng(0)
for p in sys.argv[1:]:
    pos, uv, idx, tex = load_glb(Path(p))
    th, tw = tex.shape[:2]
    k = 12
    b = rng.dirichlet([1, 1, 1], size=(len(idx), k))
    P = np.einsum("tkj,tjd->tkd", b, pos[idx]).reshape(-1, 3)
    U = np.einsum("tkj,tjd->tkd", b, uv[idx]).reshape(-1, 2)
    x, y, z = P.T
    for name, sel in (("ön/yan boyun", (y < -0.07) & (z > -0.03) & (y > -0.13)),
                      ("alt boyun", (y < -0.10) & (z > -0.03) & (y > -0.13))):
        u = np.clip((U[sel, 0] * tw).astype(int), 0, tw - 1); v = np.clip((U[sel, 1] * th).astype(int), 0, th - 1)
        L = lstar(tex[v, u].astype(np.float64))
        ref = np.percentile(L, 75)
        print(f"{Path(p).parent.parent.name:10} {name:13} n={sel.sum():6d} L* medyan {np.median(L):5.1f}  p5 {np.percentile(L,5):5.1f}  "
              f"koyu (L* < p75-20) %{100*np.mean(L < ref-20):4.1f}")
