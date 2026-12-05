from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import JSONResponse

from app.api.deps import get_store
from app.api.schemas import Issue, ReconstructResponse
from app.core.errors import issue
from app.core.jobs import JobStore
from app.pipeline.io import IMAGE_SUFFIXES, VIDEO_SUFFIXES, is_readable_image, is_video
from app.pipeline.orchestrator import JobInputs, run_job

router = APIRouter(tags=["reconstruct"])

Upload = Annotated[UploadFile | None, File()]


def _bad_request(*problems: Issue) -> JSONResponse:
    return JSONResponse(status_code=400, content={"issues": [p.model_dump() for p in problems]})


def _present(upload: UploadFile | None) -> bool:
    return upload is not None and bool(upload.filename)


def _suffix(upload: UploadFile, default: str) -> str:
    suffix = Path(upload.filename or "").suffix.lower()
    return suffix if suffix in IMAGE_SUFFIXES | VIDEO_SUFFIXES else default


@router.post("/reconstruct", response_model=ReconstructResponse)
def reconstruct(
    store: Annotated[JobStore, Depends(get_store)],
    front: Upload = None,
    right45: Upload = None,
    left45: Upload = None,
    right90: Upload = None,
    left90: Upload = None,
    video: Upload = None,
) -> ReconstructResponse | JSONResponse:
    """3D üretimi başlatır. Ağır iş kuyrukta yürür; arayüz /jobs/{id} ile yoklar."""
    required = {"front": front, "right45": right45, "left45": left45}
    if not all(_present(u) for u in required.values()):
        return _bad_request(issue("MISSING_PHOTO"))

    photos: dict[str, tuple[UploadFile, bytes]] = {}
    for slot, upload in {**required, "right90": right90, "left90": left90}.items():
        if upload is None or not upload.filename:
            continue
        data = upload.file.read()
        if not is_readable_image(data):
            if slot in required:
                return _bad_request(issue("UNSUPPORTED_FILE"))
            continue  # isteğe bağlı profil okunamadı: akış onsuz devam eder
        photos[slot] = (upload, data)

    job = store.create()
    inputs_dir = store.inputs_dir(job.job_id)
    paths: dict[str, Path] = {}
    for slot, (upload, data) in photos.items():
        paths[slot] = inputs_dir / f"{slot}{_suffix(upload, '.jpg')}"
        paths[slot].write_bytes(data)

    video_path = None
    if video is not None and is_video(video.filename):
        video_path = inputs_dir / f"video{_suffix(video, '.mp4')}"
        with video_path.open("wb") as fh:
            while chunk := video.file.read(1 << 20):
                fh.write(chunk)

    store.submit(run_job, store, job.job_id, JobInputs(photos=paths, video=video_path))
    return ReconstructResponse(job_id=job.job_id)
