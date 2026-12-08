"""YALNIZ SAYI: görünüm başına deri ve saç L* medyanı, çene üstünde 'kıyafet+diğer' piksel sayısı."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")

def main(job: Path) -> None:
    import cv2
    from app.config import get_settings
    from app.pipeline.io import extract_video_frames, load_image
    from app.pipeline.landmarks import detect
    from app.pipeline.segmentation import segment
    inp = job / "inputs"; s = get_settings()
    views = {}
    for name in ("front", "right45", "left45"):
        views[name] = load_image(next(inp.glob(f"{name}.*"))).rgb
    frames = extract_video_frames(next(inp.glob("video.*")), max_frames=s.video_max_frames, deadline_s=s.video_deadline_s)
    for i in (23, 6, 9, 13, 17):
        views[f"video_{i}"] = frames[i].rgb
    print(f"{'görünüm':9} {'deri L p10/p50/p90':>20} {'saç L p10/p50/p90':>20} {'saç_px':>7} {'çene üstü 4/5 px':>16} {'kişi_px':>8} {'4/5 tüm %':>9}")
    for name, rgb in views.items():
        m = segment(rgb, use_yolo=False)
        L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) * 100 / 255
        sk, hr = m.face_skin, m.hair
        other = m.person & ~(m.hair | m.face_skin | m.body_skin)
        obs = detect(rgb)
        chin_y = int(np.nanmax(obs.landmarks_px[:, 1])) if obs is not None else rgb.shape[0]
        above = int(other[:chin_y].sum())
        q = lambda v: "/".join(f"{x:4.1f}" for x in np.percentile(v, [10, 50, 90])) if v.size else "-"
        print(f"{name:9} {q(L[sk]):>20} {q(L[hr]):>20} {int(hr.sum()):7d} {above:16d} {int(m.person.sum()):8d} {100*other.sum()/max(m.person.sum(),1):9.1f}")

main(Path(sys.argv[1]))
