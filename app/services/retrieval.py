from app.core.config import settings
from app.services.embedding import get_embedder
from app.services.milvus_store import search_chunks


def retrieve(query: str, top_k: int | None = None) -> dict:
    top_k = top_k or settings.retrieval_top_k

    embedder = get_embedder()
    query_vector = embedder.encode([query], is_query=True)[0]
    hits = search_chunks(query_vector, top_k=top_k)

    return {
        "query": query,
        "top_k": top_k,
        "hits": hits,
    }