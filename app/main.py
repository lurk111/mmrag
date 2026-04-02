from fastapi import FastAPI

from app.api.routes.assets import router as assets_router
from app.api.routes.health import router as health_router
from app.core.config import settings

app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
)


@app.get("/")
def root():
    return {
        "message": "MM-RAG API is running",
        "docs": "/docs",
    }


app.include_router(health_router, prefix="/api/v1")
app.include_router(assets_router, prefix="/api/v1")