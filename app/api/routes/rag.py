from fastapi import APIRouter

from app.schemas.rag import RagContextRequest, RagContextResponse
from app.services.rag import build_rag_context

router = APIRouter(tags=["rag"])


@router.post("/rag/context", response_model=RagContextResponse)
def rag_context(payload: RagContextRequest):
    return build_rag_context(
        query=payload.query,
        top_k=payload.top_k,
    )