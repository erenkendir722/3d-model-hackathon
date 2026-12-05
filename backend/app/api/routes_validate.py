from typing import Annotated, get_args

from fastapi import APIRouter, File, Form, UploadFile

from app.api.schemas import PhotoSlot, ValidateResponse
from app.core.errors import issue
from app.pipeline.io import UnsupportedFileError, load_image

router = APIRouter(tags=["validate"])
_SLOTS = set(get_args(PhotoSlot))


@router.post("/validate", response_model=ValidateResponse)
def validate(
    file: Annotated[UploadFile, File()],
    slot: Annotated[str | None, Form()] = None,
) -> ValidateResponse:
    """Tek fotoğrafın uygunluk kontrolü. slot boşsa açı otomatik tahmin edilir (toplu bırakma)."""
    chosen = slot if slot in _SLOTS else None
    try:
        image = load_image(file.file.read())
    except UnsupportedFileError:
        return ValidateResponse(detected_view=chosen, issues=[issue("UNSUPPORTED_FILE")])
    del image  # TODO(Ayhan entegrasyonu): quality.check(image, chosen) → detected_view, yaw, pitch, issues
    return ValidateResponse(detected_view=chosen)
