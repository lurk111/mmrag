import re

from sqlalchemy.orm import Session

from app.models.asset import Asset
from app.models.chunk import Chunk


def normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def extract_terms(text: str) -> list[str]:
    text = normalize_text(text)

    english_terms = re.findall(r"[a-z0-9\-\._]+", text)
    chinese_terms = re.findall(r"[\u4e00-\u9fff]{1,4}", text)

    terms = english_terms + chinese_terms

    dedup = []
    seen = set()
    for t in terms:
        if t not in seen:
            seen.add(t)
            dedup.append(t)

    return dedup


def lexical_score(query: str, text: str) -> float:
    query_norm = normalize_text(query)
    text_norm = normalize_text(text)

    if not query_norm or not text_norm:
        return 0.0

    q_terms = set(extract_terms(query_norm))
    t_terms = set(extract_terms(text_norm))

    overlap = len(q_terms & t_terms) / max(len(q_terms), 1)
    phrase_bonus = 0.15 if query_norm in text_norm else 0.0

    return min(overlap + phrase_bonus, 1.0)


def lexical_search(db: Session, query_variants: list[str], top_k: int, kb_id: str | None = None, asset_id: str | None = None) -> list[dict]:
    query = db.query(Chunk, Asset).join(Asset, Chunk.asset_id == Asset.id)

    if kb_id:
        query = query.filter(Asset.kb_id == kb_id)

    if asset_id:
        query = query.filter(Asset.id == asset_id)

    rows = query.all()

    merged = {}

    for q in query_variants:
        scored = []

        for chunk, asset in rows:
            text = chunk.text or ""
            score = lexical_score(q, text)
            if score <= 0:
                continue

            scored.append(
                {
                    "chunk_id": chunk.id,
                    "kb_id": asset.kb_id,
                    "asset_id": chunk.asset_id,
                    "asset_type": asset.asset_type,
                    "source_kind": chunk.source_kind or "",
                    "source_ref_id": chunk.source_ref_id or "",
                    "page_no": int(chunk.page_no) if chunk.page_no is not None else -1,
                    "start_sec": float(chunk.start_sec) if chunk.start_sec is not None else -1.0,
                    "end_sec": float(chunk.end_sec) if chunk.end_sec is not None else -1.0,
                    "bucket_name": chunk.bucket_name or "",
                    "object_key": chunk.object_key or "",
                    "text": text,
                    "lexical_score": score,
                    "_query": q,
                }
            )

        scored.sort(key=lambda x: x["lexical_score"], reverse=True)
        scored = scored[:top_k]

        for rank, item in enumerate(scored, start=1):
            chunk_id = item["chunk_id"]
            if chunk_id not in merged:
                merged[chunk_id] = {
                    **item,
                    "_queries": [item["_query"]],
                    "_lexical_ranks": [rank],
                }
            else:
                merged[chunk_id]["_queries"].append(item["_query"])
                merged[chunk_id]["_lexical_ranks"].append(rank)
                merged[chunk_id]["lexical_score"] = max(
                    merged[chunk_id]["lexical_score"],
                    item["lexical_score"],
                )

    results = []
    for item in merged.values():
        item["matched_queries"] = list(dict.fromkeys(item.pop("_queries")))
        item["lexical_rank"] = min(item.pop("_lexical_ranks"))
        item.pop("_query", None)
        results.append(item)

    results.sort(key=lambda x: x["lexical_score"], reverse=True)
    return results[:top_k]