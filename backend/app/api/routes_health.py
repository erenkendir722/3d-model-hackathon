from fastapi import APIRouter

from app import __version__
from app.api.schemas import ComponentStatus, HealthResponse
from app.config import get_settings, resolve_device
from app.core.components import check_components

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Sunucu, cihaz ve bileşen durumu. Bileşen denetimi hafiftir: model yüklemez (ayrıntı: make doctor)."""
    settings = get_settings()
    components = {c.key: ComponentStatus(ok=c.ok, detail=c.detail) for c in check_components()}
    return HealthResponse(
        status="ok", device=resolve_device(settings.device), version=__version__, components=components
    )
