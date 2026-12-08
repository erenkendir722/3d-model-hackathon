"""YALNIZ SAYI: kişi maskesi vs doku ön planı ile bölge bölge kapsama (FLAME çerçevesi)."""

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")


def main(src: Path) -> None:
    logging.basicConfig(level=logging.ERROR)
    from app.pipeline import orchestrator as o
    from app.pipeline.export import vertex_normals
    from app.pipeline.segmentation import segment
    from app.pipeline.texture.projection import (
        Camera,
        Visibility,
        flame_ear_region,
        flame_front_lock,
        foreground_mask_weight,
        texel_surface,
        texture_foreground,
        view_weights,
    )

    inp = src / "inputs"
    photos = {p.stem: p for p in inp.iterdir() if p.stem in ("front", "right45", "left45", "right90", "left90")}
    ctx = o.Context(inputs=o.JobInputs(photos=photos, video=next(inp.glob("video.*"))))
    for fn in (o._stage_io, o._run_landmarks, o._run_fitting, o._run_nose_refine):
        fn(ctx)
    atlas = ctx.atlas if o._atlas_fits(ctx.atlas, ctx) else o._atlas_for(ctx.vertices, ctx.faces)
    raster = atlas.raster(1024)
    normals = vertex_normals(ctx.vertices, ctx.faces)
    pts, tn = texel_surface(ctx.vertices, ctx.faces, normals, raster.tri_id, raster.bary)
    vis = Visibility(ctx.vertices, ctx.faces)
    lock, ear = flame_front_lock(pts), flame_ear_region(pts)
    has_oblique = any(c["view"] in ("right45", "left45") for c in ctx.cameras)
    cams = [
        c
        for c in ctx.cameras
        if not (has_oblique and getattr(ctx.observations.get(c["view"]), "source", "mediapipe") == "yolo_pose")
    ]
    views = [(Camera.from_dict(c), img) for c in cams if (img := o._view_image(ctx, c["view"])) is not None]
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    regions = {
        "kulak": ear > 0.5,
        "yüz önü": (z > 0.03) & (y > -0.075) & (y < 0.07),
        "yanak/şakak": (z <= 0.03) & (z > -0.02) & (y > -0.06) & (y < 0.07) & (ear <= 0.5),
        "çene altı/boyun": (y <= -0.075) | ((y < -0.06) & (z <= 0.03)),
        "kafa üstü": y >= 0.07,
    }
    print("görünümler:", [c.view for c, _ in views], " y aralığı (m):", round(float(y.min()), 3), round(float(y.max()), 3))
    masks = {c.view: segment(img, use_yolo=False) for c, img in views}
    cov = {}
    for label, fg_of in (("kişi", lambda m: m.person), ("doku", texture_foreground)):
        covered = np.zeros(len(pts), bool)
        for cam, _ in views:
            fg = foreground_mask_weight(fg_of(masks[cam.view]))
            w, _ = view_weights(pts, tn, cam, vis, fg_weight=fg, front_lock=lock, ear_mask=ear)
            covered |= w > 0
        cov[label] = covered
    print(f"{'bölge':16} {'texel':>7} {'kişi maskesi':>13} {'doku ön planı':>14}")
    for name, r in regions.items():
        print(f"{name:16} {int(r.sum()):7d} {100 * cov['kişi'][r].mean():12.1f}% {100 * cov['doku'][r].mean():13.1f}%")
    print(f"{'TÜMÜ':16} {len(pts):7d} {100 * cov['kişi'].mean():12.1f}% {100 * cov['doku'].mean():13.1f}%")
    lost = cov["kişi"] & ~cov["doku"]
    if lost.any():
        print(
            "kaybedilen texel:", int(lost.sum()),
            " y medyanı (m):", round(float(np.median(y[lost])), 3),
            " y > -0,06 m olanların oranı:", round(float((y[lost] > -0.06).mean()), 3),
            " kulaktakilerin oranı:", round(float((ear[lost] > 0.5).mean()), 3),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
