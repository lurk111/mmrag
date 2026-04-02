from fastapi import APIRouter, Query

from app.services.retrieval import retrieve

router = APIRouter(tags=["search"])


@router.get("/search")
def search(
    query: str = Query(..., min_length=1),
    top_k: int = Query(default=5, ge=1, le=20),
):
    return retrieve(query=query, top_k=top_k)