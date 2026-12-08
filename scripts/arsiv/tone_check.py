"""YALNIZ SAYI: video ton eşlemesinin önce/sonra deri ve saç L*a*b* medyanları."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")

def main(job: Path) -> None:
    import cv2
    from app.config import get_settings
    from app.pipeline.io import extract_video_frames, load_image
    from app.pipeline.segmentation import segment
    from app.pipeline.texture import _match_video_tone
    from app.pipeline.texture.projection import Camera, texture_foreground
    inp = job / "inputs"; s = get_settings()
    views = []
    for name in ("front", "right45", "left45"):
        views.append((name, load_image(next(inp.glob(f"{name}.*"))).rgb))
    frames = extract_video_frames(next(inp.glob("video.*")), max_frames=s.video_max_frames, deadline_s=s.video_deadline_s)
    views += [(f"video_{i}", frames[i].rgb) for i in (23, 6, 9, 13, 17)]
    cam = lambda v, img: Camera(view=v, K=np.eye(3), R=np.eye(3), t=np.zeros(3), width=img.shape[1], height=img.shape[0])
    vlist = [(cam(v, img), img) for v, img in views]
    masks = {v: segment(img, use_yolo=False) for v, img in views}
    matched, curve = _match_video_tone(vlist, masks)
    print("eğri L:", curve.l_in, "->", curve.l_out, f"a×{curve.a_scale} b×{curve.b_scale}")
    def med(img, m):
        lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
        return "/".join(f"{np.percentile(lab[..., 0][m], p):4.1f}" for p in (10, 50, 90)) + f" a{np.median(lab[..., 1][m]):5.1f} b{np.median(lab[..., 2][m]):5.1f}"
    print(f"{'görünüm':9} {'deri önce (L p10/50/90, a, b)':>34} {'deri sonra':>34} {'saç L50 önce/sonra':>18} {'ön plan % (kişi→doku)':>22}")
    for (c, before), (_, after) in zip(vlist, matched):
        m = masks[c.view]
        fg = texture_foreground(m)
        hb = np.median(cv2.cvtColor(before.astype(np.float32)/255, cv2.COLOR_RGB2Lab)[..., 0][m.hair])
        ha = np.median(cv2.cvtColor(after.astype(np.float32)/255, cv2.COLOR_RGB2Lab)[..., 0][m.hair])
        print(f"{c.view:9} {med(before, m.face_skin):>34} {med(after, m.face_skin):>34} {hb:8.1f}/{ha:5.1f} {100*m.person.mean():9.1f}→{100*fg.mean():5.1f}")

main(Path(sys.argv[1]))
