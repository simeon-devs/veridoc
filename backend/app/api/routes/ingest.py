from fastapi import APIRouter

router = APIRouter()


@router.post("/")
async def ingest_documents():
    # TODO: Phase 3 — accept file upload or path, run ingestion pipeline
    return {"status": "stub", "message": "Ingestion not yet implemented"}


@router.get("/status")
async def ingest_status():
    # TODO: Phase 3 — return background task status
    return {"status": "idle"}
