from fastapi import APIRouter
from app.core.config import get_settings

router = APIRouter()
settings = get_settings()


@router.get("/health")
async def health():
    return {
        "status": "ok",
        "version": settings.app_version,
        "services": {
            "qdrant": "not_checked",   # Phase 2: wire live readiness check
            "postgres": "not_checked",
        },
    }
