from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi import Path as PathParam
from fastapi.responses import FileResponse

from app.api.deps import get_store
from app.api.schemas import JobStatus
from app.core.jobs import JOB_ID_PATTERN, JobStore

router = APIRouter(tags=["jobs"])

JobId = Annotated[str, PathParam(pattern=JOB_ID_PATTERN)]
Store = Annotated[JobStore, Depends(get_store)]

_OUTPUTS = {
    "model.glb": "model/gltf-binary",
    "metadata.json": "application/json",
    "export.zip": "application/zip",
}


@router.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: JobId, store: Store) -> JobStatus:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="İş bulunamadı.")
    return job


def _output(job_id: str, store: JobStore, name: str) -> FileResponse:
    job = store.get(job_id)
    path = store.outputs_dir(job_id) / name
    if job is None or job.status != "done" or not path.is_file():
        raise HTTPException(status_code=404, detail="Çıktı henüz hazır değil.")
    filename = f"burun3d_{job_id}.zip" if name == "export.zip" else None
    return FileResponse(path, media_type=_OUTPUTS[name], filename=filename)


@router.get("/jobs/{job_id}/model.glb")
def get_model(job_id: JobId, store: Store) -> FileResponse:
    return _output(job_id, store, "model.glb")


@router.get("/jobs/{job_id}/metadata.json")
def get_metadata(job_id: JobId, store: Store) -> FileResponse:
    return _output(job_id, store, "metadata.json")


@router.get("/jobs/{job_id}/export.zip")
def get_export(job_id: JobId, store: Store) -> FileResponse:
    return _output(job_id, store, "export.zip")


@router.delete("/jobs/{job_id}", status_code=204)
def delete_job(job_id: JobId, store: Store) -> Response:
    """İşe ait tüm kişisel veriyi (girdiler + çıktılar) siler."""
    if not store.delete(job_id):
        raise HTTPException(status_code=404, detail="İş bulunamadı.")
    return Response(status_code=204)
