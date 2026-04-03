from app.core.config import settings
from app.db.session import SessionLocal
from app.models.asset import Asset
from app.services.embedding import get_embedder
from app.services.lexical_search import lexical_search
from app.services.milvus_store import search_chunks
from app.services.query_rewrite import build_query_variants
from app.services.rerank import rerank_hits


def infer_focus_asset_id(query: str, kb_id: str | None = None) -> str | None:
    """
    如果 query 明显命中某个 PDF/文档文件名或内容关键词，
    则优先把检索限定到该 asset_id。
    """
    q = (query or "").strip().lower()
    if not q:
        return None

    db = SessionLocal()
    try:
        query_obj = db.query(Asset)
        if kb_id:
            query_obj = query_obj.filter(Asset.kb_id == kb_id)

        assets = query_obj.order_by(Asset.created_at.desc()).all()

        candidate_scores = []
        for a in assets:
            name = (a.original_filename or "").lower()
            cat = (a.source_category or "").lower()
            score = 0.0

            if a.asset_type == "pdf":
                score += 0.2
            if cat in {"manual", "tech_doc"}:
                score += 0.2

            for token in ["chirpstack", "manual", "说明书", "文档", "v4", "pdf"]:
                if token in q and token in name:
                    score += 0.5

            if any(k in q for k in ["端口", "默认端口", "账号", "密码", "网关", "配置", "登录", "服务器"]):
                if a.asset_type == "pdf":
                    score += 0.2
                if cat in {"manual", "tech_doc"}:
                    score += 0.2

            if score > 0:
                candidate_scores.append((score, a.id))

        if candidate_scores:
            candidate_scores.sort(key=lambda x: x[0], reverse=True)
            return candidate_scores[0][1]

        return None
    finally:
        db.close()


def retrieve(query: str, top_k: int | None = None, kb_id: str | None = None) -> dict:
    top_k = top_k or settings.retrieval_top_k
    dense_candidate_k = max(top_k * 4, settings.hybrid_dense_candidate_k)
    lexical_candidate_k = max(top_k * 4, settings.hybrid_lexical_candidate_k)

    query_variants = build_query_variants(query)
    embedder = get_embedder()

    # 文档聚焦
    focus_asset_id = infer_focus_asset_id(query=query, kb_id=kb_id)

    merged = {}

    # dense retrieval
    for q in query_variants:
        query_vector = embedder.encode([q], is_query=True)[0]
        hits = search_chunks(
            query_vector,
            top_k=dense_candidate_k,
            kb_id=kb_id,
            asset_id=focus_asset_id,
        )

        for rank, hit in enumerate(hits, start=1):
            chunk_id = hit["chunk_id"]

            if chunk_id not in merged:
                merged[chunk_id] = {
                    **hit,
                    "_queries": [q],
                    "_dense_ranks": [rank],
                    "dense_score": float(hit.get("score", 0.0)),
                    "lexical_score": 0.0,
                }
            else:
                merged[chunk_id]["_queries"].append(q)
                merged[chunk_id]["_dense_ranks"].append(rank)
                merged[chunk_id]["dense_score"] = max(
                    merged[chunk_id]["dense_score"],
                    float(hit.get("score", 0.0)),
                )
                for k, v in hit.items():
                    merged[chunk_id][k] = v

    # lexical retrieval
    db = SessionLocal()
    try:
        lexical_hits = lexical_search(
            db=db,
            query_variants=query_variants,
            top_k=lexical_candidate_k,
            kb_id=kb_id,
            asset_id=focus_asset_id,
        )
    finally:
        db.close()

    for hit in lexical_hits:
        chunk_id = hit["chunk_id"]

        if chunk_id not in merged:
            merged[chunk_id] = {
                **hit,
                "_queries": hit.get("matched_queries", []),
                "_dense_ranks": [],
                "dense_score": 0.0,
                "lexical_score": float(hit.get("lexical_score", 0.0)),
                "_lexical_rank": hit.get("lexical_rank"),
            }
        else:
            merged[chunk_id]["lexical_score"] = max(
                merged[chunk_id].get("lexical_score", 0.0),
                float(hit.get("lexical_score", 0.0)),
            )
            merged[chunk_id]["_lexical_rank"] = min(
                merged[chunk_id].get("_lexical_rank", 10**9),
                hit.get("lexical_rank", 10**9),
            )
            merged[chunk_id]["_queries"].extend(hit.get("matched_queries", []))

    merged_hits = []
    for item in merged.values():
        dense_rank = min(item["_dense_ranks"]) if item["_dense_ranks"] else None
        lexical_rank = item.get("_lexical_rank")

        rrf_score = 0.0
        if dense_rank is not None:
            rrf_score += 1.0 / (settings.retrieval_rrf_k + dense_rank)
        if lexical_rank is not None:
            rrf_score += 1.0 / (settings.retrieval_rrf_k + lexical_rank)

        item["matched_queries"] = list(dict.fromkeys(item["_queries"]))
        item["rrf_score"] = rrf_score

        item.pop("_queries", None)
        item.pop("_dense_ranks", None)
        item.pop("_lexical_rank", None)

        merged_hits.append(item)

    reranked_hits = rerank_hits(query=query, hits=merged_hits, top_k=top_k)

    return {
        "query": query,
        "kb_id": kb_id,
        "focus_asset_id": focus_asset_id,
        "query_variants": query_variants,
        "top_k": top_k,
        "hits": reranked_hits,
    }