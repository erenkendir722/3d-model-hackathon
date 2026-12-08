"""Bir işin girdileriyle akışı süreç içinde çalıştırır (worktree kodu). Ayarlar ortam değişkeninden (BURUN_*).
Kullanım: run_variant.py <iş klasörü> <çıktı kökü> <etiket>   → <çıktı kökü>/<etiket>/<iş>/outputs/"""
import logging
import sys
from pathlib import Path
sys.path.insert(0, "/Users/erenkendir/Desktop/3d-model-hackathon-doku/backend")

def main(src: Path, root: Path, label: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    for noisy in ("httpx", "urllib3", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    from app.core.jobs import JobStore
    from app.pipeline.orchestrator import JobInputs, run_job
    inp = src / "inputs"
    photos = {p.stem: p for p in inp.iterdir() if p.stem in ("front", "right45", "left45", "right90", "left90")}
    video = next((p for p in inp.iterdir() if p.stem == "video"), None)
    store = JobStore(root / label)
    job = store.create()
    run_job(store, job.job_id, JobInputs(photos=photos, video=video))
    st = store.get(job.job_id)
    print(f"SONUÇ {label}: iş={job.job_id} durum={st.status} süre={st.timings} çıktı={store.outputs_dir(job.job_id)}")

main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
