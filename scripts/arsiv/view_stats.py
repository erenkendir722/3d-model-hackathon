"""Bir işin girdilerinden YALNIZ SAYI üretir (kişisel veri kuralı: görüntü içeriği dışarı çıkmaz).

Kullanım: uv run python view_stats.py <data/runtime/<iş>>
Çıktı: video renk etiketi (primaries/transfer/matrix), görünüm başına yüz derisi medyan L*a*b*,
yüz kabuğu içindeki MediaPipe sınıf oranları, yüz bölgesi netliği.
"""

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")


def video_tags(path: Path) -> None:
    buf = path.read_bytes()
    found = []
    i = buf.find(b"colr")
    while i != -1:
        kind = buf[i + 4 : i + 8]
        if kind in (b"nclx", b"nclc"):
            found.append((kind.decode(), *struct.unpack(">HHH", buf[i + 8 : i + 14])))
        i = buf.find(b"colr", i + 4)
    head, tail = buf[:4_000_000], buf[-4_000_000:]
    codecs = sorted({c.decode() for c in (b"hvc1", b"hev1", b"avc1", b"dvh1", b"dvhe") if c in head or c in tail})
    j = buf.find(b"hvcC")
    profile = (buf[j + 5] & 0x1F) if j != -1 else None  # general_profile_idc: 1 Main, 2 Main10
    dolby = any(t in head or t in tail for t in (b"dvcC", b"dvvC"))
    print(f"video: codec={codecs} hevc_profile_idc={profile} dolby_vision={dolby} colr={found[:3]}")
    print("  (primaries 1=BT709 9=BT2020 12=P3; transfer 1=BT709 18=HLG 16=PQ; matrix 1=BT709 9=BT2020)")


def main(job: Path) -> None:
    import cv2

    from app.config import get_settings
    from app.pipeline.io import extract_video_frames, load_image
    from app.pipeline.landmarks import detect
    from app.pipeline.segmentation import segment

    inp = job / "inputs"
    vids = list(inp.glob("video.*"))
    if vids:
        video_tags(vids[0])

    s = get_settings()
    views: dict[str, np.ndarray] = {}
    for name in ("front", "right45", "left45", "right90", "left90"):
        hits = list(inp.glob(f"{name}.*"))
        if hits:
            views[name] = load_image(hits[0]).rgb
    if vids:
        frames = extract_video_frames(vids[0], max_frames=s.video_max_frames, deadline_s=s.video_deadline_s)
        for i, f in enumerate(frames):
            views[f"video_{i}"] = f.rgb

    print(f"{'görünüm':10} {'boyut':>11} {'deri_px':>8} {'L':>5} {'a':>5} {'b':>5} {'yaw':>6} "
          f"{'net':>6}  kabuk içi sınıf % [0 arka,1 saç,2 vücut,3 yüz,4 kıyafet,5 diğer]")
    for name, rgb in views.items():
        m = segment(rgb, use_yolo=False)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        sk = m.face_skin
        if sk.sum() < 100:
            print(f"{name:10} {str(rgb.shape[:2]):>11} deri yok")
            continue
        L = np.median(lab[..., 0][sk]) * 100 / 255
        a = np.median(lab[..., 1][sk]) - 128
        b = np.median(lab[..., 2][sk]) - 128
        obs = detect(rgb)
        yaw = f"{obs.yaw:6.1f}" if obs is not None else "   yok"
        cls_txt, sharp = "-", float("nan")
        if obs is not None:
            pts = np.asarray(obs.landmarks_px, np.float32)
            pts = pts[np.isfinite(pts).all(axis=1)]
            hull = cv2.convexHull(pts.astype(np.int32))
            hm = np.zeros(rgb.shape[:2], np.uint8)
            cv2.fillConvexPoly(hm, hull, 1)
            inside = hm.astype(bool)
            # sınıf haritası: Masks'tan geri kur (0 arka, 1 saç, 2 vücut, 3 yüz, 4/5 = kişi ama hiçbiri)
            cat = np.zeros(rgb.shape[:2], np.uint8)
            cat[m.person] = 4
            cat[m.hair] = 1
            cat[m.body_skin] = 2
            cat[m.face_skin] = 3
            fr = [100 * float((cat[inside] == c).mean()) for c in range(5)]
            cls_txt = " ".join(f"{v:5.1f}" for v in fr) + "  (4 = kıyafet+diğer)"
            x, y, w, h = cv2.boundingRect(hull)
            crop = cv2.cvtColor(rgb[y : y + h, x : x + w], cv2.COLOR_RGB2GRAY)
            crop = cv2.resize(crop, (400, max(1, round(400 * h / max(w, 1)))), interpolation=cv2.INTER_AREA)
            sharp = float(cv2.Laplacian(crop, cv2.CV_64F).var())
        print(f"{name:10} {str(rgb.shape[:2]):>11} {int(sk.sum()):8d} {L:5.1f} {a:5.1f} {b:5.1f} {yaw} {sharp:6.0f}  {cls_txt}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
