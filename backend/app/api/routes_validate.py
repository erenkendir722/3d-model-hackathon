import logging
from typing import Annotated, get_args

from fastapi import APIRouter, File, Form, UploadFile

from app.api.schemas import PhotoSlot, ValidateResponse
from app.core.errors import issue
from app.pipeline.io import UnsupportedFileError, load_image

log = logging.getLogger(__name__)
router = APIRouter(tags=["validate"])
_SLOTS = set(get_args(PhotoSlot))


@router.post("/validate", response_model=ValidateResponse)
def validate(
    file: Annotated[UploadFile, File()],
    slot: Annotated[str | None, Form()] = None,
) -> ValidateResponse:
    """Tek fotoğrafın uygunluk kontrolü. slot boşsa açı otomatik tahmin edilir (toplu bırakma).

    Uyar ama kilitleme: UNSUPPORTED_FILE dışındaki her sorun `warning` döner, üretimi durdurmaz.
    Kontrol modülü ya da modeli yoksa (make models) sorun listesi boş döner; yükleme sürer.
    """
    chosen = slot if slot in _SLOTS else None
    try:
        image = load_image(file.file.read())
    except UnsupportedFileError:
        return ValidateResponse(detected_view=chosen, issues=[issue("UNSUPPORTED_FILE")])
    try:
        from app.pipeline.quality import evaluate  # Ayhan: MediaPipe + YOLO-seg, fonksiyon içinde yüklenir

        report = evaluate(image.rgb, chosen)
    except (ImportError, FileNotFoundError) as exc:  # kurulum eksik: her yüklemede uzun hata izi basılmasın
        log.warning("fotoğraf kontrolü kullanılamıyor (%s); uyarısız devam ediliyor", exc)
        return ValidateResponse(detected_view=chosen)
    except Exception:
        log.exception("fotoğraf kontrolü başarısız; uyarısız devam ediliyor")
        return ValidateResponse(detected_view=chosen)
    return ValidateResponse(
        detected_view=report.detected_view,
        yaw=report.yaw,
        pitch=report.pitch,
        # Sözleşme sınırında da garanti: hiçbir fotoğraf kontrolü "Oluştur"u kilitlemez.
        issues=[i.model_copy(update={"severity": "warning"}) for i in report.issues],
    )
