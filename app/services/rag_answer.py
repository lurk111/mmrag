from app.core.config import settings
from app.services.qwen_client import generate_with_qwen
from app.services.rag import build_rag_context


def ask_with_rag(query: str, top_k: int | None = None, kb_id: str | None = None) -> dict:
    top_k = top_k or settings.rag_ask_top_k

    rag_bundle = build_rag_context(query=query, top_k=top_k, kb_id=kb_id)
    llm_result = generate_with_qwen(
        system_prompt=rag_bundle["system_prompt"],
        user_prompt=rag_bundle["user_prompt"],
    )

    return {
        "query": query,
        "kb_id": kb_id,
        "top_k": top_k,
        "answer": llm_result["answer"],
        "citations": rag_bundle["citations"],
        "context": rag_bundle["context"],
        "system_prompt": rag_bundle["system_prompt"],
        "user_prompt": rag_bundle["user_prompt"],
        "model_path": llm_result.get("model_path"),
        "device": llm_result.get("device"),
        "active_model_key": llm_result.get("active_model_key"),
        "active_model_label": llm_result.get("active_model_label"),
    }