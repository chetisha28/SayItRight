"""FastAPI application entrypoint for SayItRight.

Run from repository root:
    uvicorn backend.main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings
from backend.database import DatabaseManager
from backend.routes import router
from backend.services.documents import DocumentService
from backend.services.gradium_service import GradiumService
from backend.services.pipeline_service import PipelineService


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI app with single-startup pipeline lifespan."""
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        db = DatabaseManager(cfg.db_path)
        pipeline_service = PipelineService(settings=cfg, db=db)
        gradium_service = GradiumService(settings=cfg, pipeline_service=pipeline_service, db=db)
        document_service = DocumentService(settings=cfg, pipeline_service=pipeline_service)

        application.state.settings = cfg
        application.state.db = db
        application.state.pipeline_service = pipeline_service
        application.state.gradium_service = gradium_service
        application.state.document_service = document_service
        try:
            yield
        finally:
            document_service.clear_all_temp_files()

    application = FastAPI(
        title="SayItRight API",
        description="ML + NLP + Hybrid RAG + Gradium Closed-Loop Voice Enhancement API",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(router)
    return application


app = create_app()
