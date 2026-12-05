"""FastAPI uygulaması. Çalıştırma: make backend (geliştirme) · make demo (tek port)."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api import routes_health, routes_jobs, routes_reconstruct, routes_validate
from app.config import get_settings
from app.core.jobs import JobStore
from app.pipeline.orchestrator import warmup


def create_app() -> FastAPI:
    settings = get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    store = JobStore(settings.data_dir)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # Isınma iş kuyruğunda ilk sırada koşar: sunucu hemen açılır, ilk iş ısınmanın bitmesini bekler.
        store.submit(warmup)
        yield
        store.shutdown()

    app = FastAPI(title="Burun 3D API", version=__version__, lifespan=lifespan)
    app.state.jobs = store
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    for module in (routes_health, routes_validate, routes_reconstruct, routes_jobs):
        app.include_router(module.router, prefix="/api")

    if settings.serve_frontend and settings.frontend_dist.is_dir():
        # /api yönlendiricilerinden SONRA bağlanmalı; yoksa API yollarını gölgeler.
        app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")
    return app


app = create_app()
