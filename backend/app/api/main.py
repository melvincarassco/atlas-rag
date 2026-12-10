from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.dependencies import AppContainer
from backend.app.api.routes import router
from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Application factory enabling dependency injection for tests and production."""
    settings = get_settings()
    configure_logging(
        log_level=settings.log_level,
        json_logs=settings.env == "prod",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not hasattr(app.state, "container"):
            app.state.container = container or AppContainer(settings=settings)
        yield

    app = FastAPI(
        title="AtlasRAG API",
        version="0.1.0",
        description="Production multi-tenant hybrid RAG engine with RRF, reranking, and citations.",
        lifespan=lifespan,
    )
    if container is not None:
        app.state.container = container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()


def run() -> None:
    uvicorn.run("backend.app.api.main:app", host="0.0.0.0", port=8000, reload=False)
