"""YALNIZ SAYI: profil kamerasını ön kontur ICP'siyle (2B benzerlik, döndürme dahil) hizalama prototipi."""
import pickle
import sys

import numpy as np

sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")
from app.pipeline import orchestrator as orc
from app.pipeline.export import vertex_normals
from app.pipeline.flame.embedding import find_anatomical_flame_vertices
from app.pipeline.segmentation import segment
from app.pipeline.texture.projection import (FLAME_HEAD_VERTEX_COUNT, Camera, Visibility, project, texel_surface,
                                              texture_foreground, view_weights)


def render_mask(vertices, faces, cam, scale=0.5):
    import open3d as o3d
    head = (faces < FLAME_HEAD_VERTEX_COUNT).all(axis=1)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces[head].astype(np.uint32)))
    w, h = int(cam.width * scale), int(cam.height * scale)
    ys, xs = np.mgrid[0:h, 0:w]
    pix = np.stack([(xs.ravel() + 0.5) / scale, (ys.ravel() + 0.5) / scale, np.ones(h * w)], axis=1)
    d = (pix @ np.linalg.inv(cam.K).T) @ cam.R
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rays = o3d.core.Tensor(np.hstack([np.broadcast_to(cam.center, d.shape), d]).astype(np.float32))
    hit = scene.cast_rays(rays)["primitive_ids"].numpy() != scene.INVALID_ID
    return hit.reshape(h, w)


def front_contour(mask, face_right: bool):
    """satır → yüz yönündeki en uç x (maske ölçeğinde)."""
    rows, xs = [], []
    for y in range(mask.shape[0]):
        f = np.flatnonzero(mask[y])
        if len(f) >= 4:
            rows.append(y)
            xs.append(f[-1] if face_right else f[0])
    return np.asarray(rows, float), np.asarray(xs, float)


def similarity(p, q, w):
    """Ağırlıklı Umeyama: q ≈ s R p + t."""
    ws = w / w.sum()
    pc, qc = (p * ws[:, None]).sum(0), (q * ws[:, None]).sum(0)
    P, Q = p - pc, q - qc
    H = (P * ws[:, None]).T @ Q
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    var = (ws * (P ** 2).sum(1)).sum()
    s = float(np.trace(np.diag(S) @ D) / var)
    return s, R, qc - s * R @ pc


def main() -> None:
    from scipy.spatial import cKDTree
    ctx, _, _ = pickle.loads(open("/private/tmp/claude-501/s/505830042782/scratchpad/fit_cache.pkl", "rb").read())
    v, f = ctx.vertices, ctx.faces
    lms = find_anatomical_flame_vertices()
    print("anatomik:", sorted(lms))
    for name in ("right90", "left90"):
        cam = Camera.from_dict(next(c for c in ctx.cameras if c["view"] == name))
        img = orc._view_image(ctx, name)
        m = segment(img, use_yolo=False)
        sc = 0.5
        mesh_m = render_mask(v, f, cam, sc)
        import cv2
        photo_m = cv2.resize(m.person.astype(np.uint8), (mesh_m.shape[1], mesh_m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        tip_px, _ = project(v[[lms["pronasale"]]], cam)
        back_px, _ = project(v[:FLAME_HEAD_VERTEX_COUNT].mean(0, keepdims=True), cam)
        face_right = bool(tip_px[0, 0] > back_px[0, 0])
        g_px, _ = project(v[[lms["glabella"]]], cam)
        from app.pipeline.flame.embedding import load_mp_flame_embedding
        emb = load_mp_flame_embedding()
        chin3d = emb.evaluate_numpy(v, f)[list(np.asarray(emb.mp_indices)).index(152)]
        c_px, _ = project(chin3d[None], cam)
        r_g, r_c = g_px[0, 1] * sc, c_px[0, 1] * sc
        L = r_c - r_g
        mr, mx = front_contour(mesh_m, face_right)
        pr, px = front_contour(photo_m, face_right)
        sel_m = (mr > r_g - 0.30 * L) & (mr < r_c + 0.10 * L)
        sel_p = (pr > r_g - 0.6 * L) & (pr < r_c + 0.4 * L)
        P = np.stack([mx[sel_m], mr[sel_m]], 1)
        Q = np.stack([px[sel_p], pr[sel_p]], 1)
        tree = cKDTree(Q)
        s, R, t = 1.0, np.eye(2), np.zeros(2)
        d0, _ = tree.query(P)
        for it in range(40):
            Pt = s * P @ R.T + t
            d, nn = tree.query(Pt)
            k = 1.345 * max(np.median(d), 1.0)
            w = np.where(d <= k, 1.0, k / d)
            s, R, t = similarity(P, Q[nn], w)
        d1, _ = tree.query(s * P @ R.T + t)
        th = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        print(f"{name}: yüz {'sağda' if face_right else 'solda'}, kontur noktası {len(P)}, "
              f"önce medyan {d0.mean()/sc:.1f} px (medyan {np.median(d0)/sc:.1f}), sonra ort {d1.mean()/sc:.1f} px (medyan {np.median(d1)/sc:.1f}); "
              f"ölçek {s:.3f}, dönme {th:+.1f}°, öteleme {t[0]/sc:+.0f},{t[1]/sc:+.0f} px")
        # yeni kamera: R' = Rz R, t' = Rz t, f' = s f, c' = s Rθ c + τ  (tam çözünürlükte)
        Rz = np.eye(3); Rz[:2, :2] = R
        K = cam.K.copy(); c = K[:2, 2]
        tau = t / sc + (s * R @ np.array([0.5, 0.5]) - np.array([0.5, 0.5])) * 0  # piksel merkezi farkı ihmal
        K2 = K.copy(); K2[0, 0] *= s; K2[1, 1] *= s; K2[:2, 2] = s * R @ c + t / sc
        cam2 = Camera(name, K2, Rz @ cam.R, Rz @ cam.t, cam.width, cam.height)
        # doğrulama: yeni kamerada yan/arka kafa texel'lerinin arka plana düşen oranı
        mesh2 = render_mask(v, f, cam2, sc)
        for lab, mm in (("eski", mesh_m), ("yeni", mesh2)):
            on_bg = (mm & ~photo_m).sum() / max(mm.sum(), 1)
            skin = (m.face_skin | (m.body_skin if m.body_skin is not None else False))
            skin_s = cv2.resize(skin.astype(np.uint8), (mm.shape[1], mm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            skin_miss = (skin_s & ~mm).sum() / max(skin_s.sum(), 1)
            print(f"    {lab}: mesh→arka plan %{100*on_bg:.1f}, deri mesh dışında %{100*skin_miss:.1f}")
        mr2, mx2 = front_contour(mesh2, face_right)
        dd = []
        for r_, x_ in zip(mr2, mx2):
            if r_g - 0.3 * L < r_ < r_c + 0.1 * L:
                j = np.searchsorted(pr, r_)
                if j < len(pr) and pr[j] == r_:
                    dd.append(abs(px[j] - x_))
        print(f"    yeni kamerada ön kontur satır farkı ort {np.mean(dd)/sc:.1f} px, medyan {np.median(dd)/sc:.1f} px")


main()
