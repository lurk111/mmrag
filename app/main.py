from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes.assets import router as assets_router
from app.api.routes.health import router as health_router
from app.api.routes.indexing import router as indexing_router
from app.api.routes.kbs import router as kbs_router
from app.api.routes.rag import router as rag_router
from app.api.routes.search import router as search_router
from app.api.routes.workbench import router as workbench_router
from app.core.config import settings
from app.platform.routes import router as platform_router

app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
)

STATIC_DIR = Path(__file__).resolve().parent / "platform" / "static"
app.mount("/platform/static", StaticFiles(directory=str(STATIC_DIR)), name="platform_static")


@app.get("/")
def root():
    return {
        "message": "MM-RAG API is running",
        "docs": "/docs",
        "platform": "/platform",
        "workbench": "/workbench",
    }


app.include_router(health_router, prefix="/api/v1")
app.include_router(assets_router, prefix="/api/v1")
app.include_router(indexing_router, prefix="/api/v1")
app.include_router(search_router, prefix="/api/v1")
app.include_router(rag_router, prefix="/api/v1")
app.include_router(kbs_router, prefix="/api/v1")
app.include_router(workbench_router, prefix="/api/v1")
app.include_router(platform_router)