"""YALNIZ SAYI. Önbellekteki oturtma (fit_cache.pkl) üzerinde doku denemeleri: her deneme bir çıktı klasörü yazar.
Kullanım: bake_exp.py <iş klasörü> <çıktı kökü> <etiket> [ayar=değer ...]
Ayarlar BURUN_* ortam değişkeni gibi config alanlarıdır (ör. texture_size=4096); 'hires=1' tam çözünürlük örnekleme.
"""
import json
import logging
import os
import pickle
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")
CACHE = Path("/private/tmp/claude-501/s/505830042782/scratchpad/fit_cache.pkl")


def main(job: Path, root: Path, label: str, opts: dict[str, str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    for noisy in ("httpx", "urllib3", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    for k, v in opts.items():
        os.environ[f"BURUN_{k.upper()}"] = v
    from app.config import get_settings
    get_settings.cache_clear()
    import app.pipeline.texture as tex_mod
    for k in [k for k in list(os.environ) if k.startswith("BURUN_T_")]:
        name = k.removeprefix("BURUN_T_")
        setattr(tex_mod, name, type(getattr(tex_mod, name))(os.environ.pop(k)))
        print("ayar", name, getattr(tex_mod, name))
    from app.pipeline import orchestrator as orc

    ctx, _, _ = pickle.loads(CACHE.read_bytes())
    ctx.inputs = orc.JobInputs(
        photos={p.stem: p for p in (job / "inputs").iterdir() if p.stem in ("front", "right45", "left45", "right90", "left90")},
        video=next((p for p in (job / "inputs").iterdir() if p.stem == "video"), None),
    )
    only = opts.pop("_views", None) if False else os.environ.pop("BURUN__VIEWS", None)
    if only:
        keep = only.split(",")
        ctx.cameras = [c for c in ctx.cameras if any(c["view"] == k or (k == "video" and c["view"].startswith("video_")) for k in keep)]
    t = time.perf_counter()
    orc._stage_texture(ctx)
    dt = time.perf_counter() - t
    out = root / label
    out.mkdir(parents=True, exist_ok=True)
    orc._stage_export(ctx, out)
    from app.pipeline import export
    export.write_metadata(out / "metadata.json", orc._metadata(ctx, {"texture": round(dt, 3)}))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"SONUÇ {label}: doku {dt:.1f} sn, tepe bellek {peak:.0f} MB, glb {(out / 'model.glb').stat().st_size / 2**20:.1f} MB")


main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], dict(a.split("=", 1) for a in sys.argv[4:]))
