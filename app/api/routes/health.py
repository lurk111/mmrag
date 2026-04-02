from fastapi import APIRouter

from app.services.health import run_health_checks

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    return run_health_checks()