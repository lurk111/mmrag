from app.core.config import settings
from app.services.embedding import get_embedder
from app.services.milvus_store import search_chunks
from app.services.query_rewrite import build_query_variants
from app.services.rerank import rerank_hits


def retrieve(query: str, top_k: int | None = None) -> dict:
    top_k = top_k or settings.retrieval_top_k
    candidate_k = max(top_k * 4, 12)

    query_variants = build_query_variants(query)
    embedder = get_embedder()

    merged = {}

    for q in query_variants:
        query_vector = embedder.encode([q], is_query=True)[0]
        hits = search_chunks(query_vector, top_k=candidate_k)

        for hit in hits:
            chunk_id = hit["chunk_id"]

            if chunk_id not in merged:
                merged[chunk_id] = {
                    **hit,
                    "_queries": [q],
                    "_scores": [float(hit.get("score", 0.0))],
                }
            else:
                merged[chunk_id]["_queries"].append(q)
                merged[chunk_id]["_scores"].append(float(hit.get("score", 0.0)))

                # 保留最新字段即可
                for k, v in hit.items():
                    merged[chunk_id][k] = v

    merged_hits = []
    for item in merged.values():
        dense_score = max(item.pop("_scores"))
        matched_queries = list(dict.fromkeys(item.pop("_queries")))

        item["dense_score"] = dense_score
        item["matched_queries"] = matched_queries
        merged_hits.append(item)

    reranked_hits = rerank_hits(query=query, hits=merged_hits, top_k=top_k)

    return {
        "query": query,
        "query_variants": query_variants,
        "top_k": top_k,
        "hits": reranked_hits,
    }