from fastapi import APIRouter

router = APIRouter()


@router.post("/run")
async def run_evaluation():
    # TODO: Phase 5 — trigger RAGAS harness, return results
    return {"status": "stub", "message": "Evaluation not yet implemented"}


@router.get("/results")
async def get_results():
    # TODO: Phase 5 — return latest ablation results from data/eval/results/
    return {"results": []}
