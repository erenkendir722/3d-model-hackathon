"""FastAPI uygulaması. Çalıştırma: make backend (geliştirme) · make demo (tek port)."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api import routes_health
from app.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Burun 3D API", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(routes_health.router, prefix="/api")
    # TODO(Eren): routes_validate, routes_reconstruct, routes_jobs (sözleşme: docs/api.md)
    # TODO(Eren): açılışta ısınma (MediaPipe, torch, UV raster yükleme); süre ölçümüne girmez.

    if settings.serve_frontend and settings.frontend_dist.is_dir():
        # /api yönlendiricilerinden SONRA bağlanmalı; yoksa API yollarını gölgeler.
        app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")
    return app


app = create_app()
