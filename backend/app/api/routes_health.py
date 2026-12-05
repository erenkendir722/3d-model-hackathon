from fastapi import APIRouter

from app import __version__
from app.api.schemas import HealthResponse
from app.config import get_settings, resolve_device

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(status="ok", device=resolve_device(settings.device), version=__version__)
