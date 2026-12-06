import io
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi import Path as PathParam
from fastapi.responses import FileResponse
from PIL import Image

from app.api.deps import get_store
from app.api.schemas import JobStatus, PhotoSlot
from app.core.jobs import JOB_ID_PATTERN, JobStore
from app.pipeline.io import IMAGE_SUFFIXES, UnsupportedFileError, load_image

router = APIRouter(tags=["jobs"])

JobId = Annotated[str, PathParam(pattern=JOB_ID_PATTERN)]
Store = Annotated[JobStore, Depends(get_store)]

_OUTPUTS = {
    "model.glb": "model/gltf-binary",
    "metadata.json": "application/json",
    "export.zip": "application/zip",
}
_PHOTO_JPEG_QUALITY = 92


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


def _input_photo(store: JobStore, job_id: str, slot: str) -> Path | None:
    """/reconstruct'ın kaydettiği fotoğraf: inputs/<alan><uzantı>, uzantı IMAGE_SUFFIXES'ten."""
    inputs = store.inputs_dir(job_id)
    for suffix in sorted(IMAGE_SUFFIXES):
        path = inputs / f"{slot}{suffix}"
        if path.is_file():
            return path
    return None


@router.get(
    "/jobs/{job_id}/photos/{slot}.jpg",
    response_class=Response,
    responses={200: {"content": {"image/jpeg": {}}}, 404: {"description": "Bu açıya ait fotoğraf yok"}},
)
def get_photo(job_id: JobId, slot: PhotoSlot, store: Store) -> Response:
    """Oturtmada kullanılan görüntünün kendisi (bindirme görünümü; Chrome HEIC açamıyor).

    Orkestratörle aynı çağrı, load_image(yol): EXIF yönü uygulanmış, uzun kenar 1600 px. Boyutu bu yüzden
    metadata.cameras'taki width × height ile birebir aynıdır. Akışa dokunmaz; yüklenen dosya istek gelince
    yeniden işlenir. no-store: "Verilerimi sil"den sonra tarayıcı önbelleğinde yüz fotoğrafı kalmasın.
    """
    path = _input_photo(store, job_id, slot) if store.get(job_id) is not None else None
    if path is None:
        raise HTTPException(status_code=404, detail="Bu açıya ait fotoğraf yok.")
    try:
        image = load_image(path)
    except UnsupportedFileError:  # okunamayan (ya da bu arada silinen) dosya akışta da kullanılmadı
        raise HTTPException(status_code=404, detail="Bu açıya ait fotoğraf yok.") from None
    buf = io.BytesIO()
    Image.fromarray(image.rgb).save(buf, format="JPEG", quality=_PHOTO_JPEG_QUALITY)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.delete("/jobs/{job_id}", status_code=204)
def delete_job(job_id: JobId, store: Store) -> Response:
    """İşe ait tüm kişisel veriyi (girdiler + çıktılar) siler."""
    if not store.delete(job_id):
        raise HTTPException(status_code=404, detail="İş bulunamadı.")
    return Response(status_code=204)
