from fastapi import APIRouter

from app.schemas.rag import (
    RagAskRequest,
    RagAskResponse,
    RagContextRequest,
    RagContextResponse,
)
from app.services.rag import build_rag_context
from app.services.rag_answer import ask_with_rag

router = APIRouter(tags=["rag"])


@router.post("/rag/context", response_model=RagContextResponse)
def rag_context(payload: RagContextRequest):
    return build_rag_context(
        query=payload.query,
        top_k=payload.top_k,
        kb_id=payload.kb_id,
    )


@router.post("/rag/ask", response_model=RagAskResponse)
def rag_ask(payload: RagAskRequest):
    return ask_with_rag(
        query=payload.query,
        top_k=payload.top_k,
        kb_id=payload.kb_id,
    )