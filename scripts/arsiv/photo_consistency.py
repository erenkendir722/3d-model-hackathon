"""YALNIZ SAYI. Bir GLB çıktısını her fotoğraf kamerasından yeniden çizer ve fotoğrafla kıyaslar.
Kullanım: photo_consistency.py <job_inputs_dir> <outputs_dir> [<outputs_dir> ...]

Görünüm × bölge: ΔE76 (L*a*b* renk farkı, düşük iyi), ΔL (ortalama parlaklık farkı, + = model parlak),
keskinlik oranı (modelin Laplace enerjisi / fotoğrafınki; 1'e yakın iyi, düşük = bulanık).
Yalnız yüz derisi + saç maskesinde ve mesh'in vurduğu piksellerde ölçülür.
"""
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")


def load_glb(path: Path):
    from PIL import Image
    b = path.read_bytes()
    jlen = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20 : 20 + jlen])
    bin0 = 20 + jlen + 8

    def acc(i, dtype, ncomp):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        off = bin0 + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(b, dtype=dtype, count=a["count"] * ncomp, offset=off).reshape(a["count"], ncomp)

    prim = j["meshes"][0]["primitives"][0]
    pos = acc(prim["attributes"]["POSITION"], np.float32, 3)
    uv = acc(prim["attributes"]["TEXCOORD_0"], np.float32, 2)
    ia = j["accessors"][prim["indices"]]
    idt = {5125: np.uint32, 5123: np.uint16}[ia["componentType"]]
    idx = acc(prim["indices"], idt, 1).reshape(-1, 3).astype(np.int64)
    im = j["images"][0]
    bv = j["bufferViews"][im["bufferView"]]
    tex = np.asarray(Image.open(io.BytesIO(b[bin0 + bv.get("byteOffset", 0) : bin0 + bv.get("byteOffset", 0) + bv["byteLength"]])).convert("RGB"))
    return pos, uv, idx, tex


def region_of(p: np.ndarray) -> np.ndarray:
    """Kanonik FLAME çerçevesinde kaba bölge etiketi."""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    lab = np.full(len(p), "diğer", dtype=object)
    lab[(y < -0.07)] = "boyun"
    lab[(y > 0.05) & (z > 0.0)] = "alın"
    lab[(y > 0.05) & (z <= 0.0)] = "kafa üstü/arka"
    lab[(x > 0.06) & (y > -0.05) & (y < 0.04) & (z < 0.02)] = "kulak"
    lab[(x > 0.02) & (x <= 0.065) & (y > -0.06) & (y < 0.012) & (z > 0.0)] = "yanak"
    lab[(x <= 0.05) & (y >= 0.008) & (y <= 0.045) & (z > 0.015) & (x > 0.009)] = "göz/kaş"
    lab[(x < 0.02) & (y > -0.03) & (y < 0.03) & (z > 0.055)] = "burun"
    lab[(x < 0.03) & (y >= -0.058) & (y <= -0.028) & (z > 0.03)] = "ağız"
    lab[(x < 0.035) & (y < -0.058) & (y >= -0.09) & (z > 0.02)] = "çene"
    return lab


def main(inputs: Path, outs: list[Path]) -> None:
    import cv2
    import open3d as o3d
    from app.pipeline.io import load_image
    from app.pipeline.segmentation import segment
    from app.pipeline.texture.projection import Camera

    photos = {}
    for slot in ("front", "right45", "left45", "right90", "left90"):
        p = next(inputs.glob(f"{slot}.*"), None)
        if p is not None:
            photos[slot] = load_image(p).rgb
    masks = {s: segment(img, use_yolo=False) for s, img in photos.items()}
    regions = ["alın", "göz/kaş", "burun", "yanak", "ağız", "çene", "kulak", "boyun", "kafa üstü/arka", "TÜM YÜZ"]
    for out in outs:
        pos, uv, idx, tex = load_glb(out / "model.glb")
        meta = json.loads((out / "metadata.json").read_text())
        th, tw = tex.shape[:2]
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(pos.astype(np.float32)), o3d.core.Tensor(idx.astype(np.uint32)))
        tex_lab = cv2.cvtColor(tex, cv2.COLOR_RGB2LAB).astype(np.float32)
        print(f"\n=== {out}  doku {tw}x{th}")
        print(f"{'görünüm':8} {'bölge':15} {'px':>7} {'ΔE':>6} {'ΔL':>6} {'keskinlik':>9}")
        for cam_d in meta["cameras"]:
            slot = cam_d["view"]
            if slot not in photos:
                continue
            cam = Camera.from_dict(cam_d)
            img = photos[slot]
            h, w = img.shape[:2]
            ys, xs = np.mgrid[0:h, 0:w]
            pix = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(h * w)], axis=1)
            d = (pix @ np.linalg.inv(cam.K).T) @ cam.R
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            rays = o3d.core.Tensor(np.hstack([np.broadcast_to(cam.center, d.shape), d]).astype(np.float32))
            ans = scene.cast_rays(rays)
            prim = ans["primitive_ids"].numpy()
            hit = prim != scene.INVALID_ID
            bu = ans["primitive_uvs"].numpy()
            tri = idx[prim[hit]]
            b1, b2 = bu[hit, 0], bu[hit, 1]
            b0 = 1 - b1 - b2
            uvp = uv[tri[:, 0]] * b0[:, None] + uv[tri[:, 1]] * b1[:, None] + uv[tri[:, 2]] * b2[:, None]
            p3 = pos[tri[:, 0]] * b0[:, None] + pos[tri[:, 1]] * b1[:, None] + pos[tri[:, 2]] * b2[:, None]
            # glTF UV: v aşağı (görüntü satırı = v * h)
            mx = np.clip(uvp[:, 0] * tw - 0.5, 0, tw - 1).astype(np.float32)
            my = np.clip(uvp[:, 1] * th - 0.5, 0, th - 1).astype(np.float32)
            render = np.zeros((h * w, 3), np.float32)
            x0 = np.floor(mx).astype(np.int64); y0 = np.floor(my).astype(np.int64)
            x1 = np.minimum(x0 + 1, tw - 1); y1 = np.minimum(y0 + 1, th - 1)
            fx = (mx - x0)[:, None]; fy = (my - y0)[:, None]
            tf = tex.astype(np.float32)
            render[hit] = (tf[y0, x0] * (1 - fx) * (1 - fy) + tf[y0, x1] * fx * (1 - fy)
                           + tf[y1, x0] * (1 - fx) * fy + tf[y1, x1] * fx * fy)
            render = render.reshape(h, w, 3)
            hitm = hit.reshape(h, w)
            lab_r = cv2.cvtColor(np.clip(render, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
            lab_p = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
            lab_r[..., 0] *= 100 / 255; lab_p[..., 0] *= 100 / 255
            lab_r[..., 1:] -= 128; lab_p[..., 1:] -= 128
            de = np.linalg.norm(lab_r - lab_p, axis=2)
            dl = lab_r[..., 0] - lab_p[..., 0]
            lap_r = np.abs(cv2.Laplacian(cv2.GaussianBlur(lab_r[..., 0], (0, 0), 0.8), cv2.CV_32F))
            lap_p = np.abs(cv2.Laplacian(cv2.GaussianBlur(lab_p[..., 0], (0, 0), 0.8), cv2.CV_32F))
            m = masks[slot]
            valid = hitm & (m.face_skin | m.hair) & cv2.erode(hitm.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            reg = np.full(h * w, "", dtype=object)
            reg[hit] = region_of(p3)
            reg = reg.reshape(h, w)
            from app.pipeline.texture.projection import flame_ear_region
            extra = {}
            er = np.zeros(h * w, np.float32); er[hit] = flame_ear_region(p3); er = er.reshape(h, w)
            pp = np.zeros((h * w, 3), np.float32); pp[hit] = p3; pp = pp.reshape(h, w, 3)
            extra["kepçe"] = er > 0.5
            extra["kulak arkası"] = (np.abs(pp[..., 0]) > 0.05) & (pp[..., 1] > -0.05) & (pp[..., 1] < 0.04) & (pp[..., 2] < -0.02) & (er < 0.1)
            for r in regions + list(extra):
                if r in extra:
                    sel = valid & extra[r]
                else:
                    sel = valid & (reg != "") & ((reg == r) if r != "TÜM YÜZ" else np.isin(reg, ["alın", "göz/kaş", "burun", "yanak", "ağız", "çene"]))
                n = int(sel.sum())
                if n < 200:
                    continue
                sharp = lap_r[sel].mean() / max(lap_p[sel].mean(), 1e-6)
                print(f"{slot:8} {r:15} {n:7d} {de[sel].mean():6.1f} {dl[sel].mean():+6.1f} {sharp:9.2f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
