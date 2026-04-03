from app.services.retrieval import retrieve


def _normalize_page_no(page_no: int | None) -> int | None:
    if page_no is None or page_no < 0:
        return None
    return int(page_no)


def _normalize_time(value: float | None) -> float | None:
    if value is None or value < 0:
        return None
    return float(value)


def deduplicate_hits(hits: list[dict]) -> list[dict]:
    seen = set()
    deduped = []

    for hit in hits:
        key = (
            hit.get("asset_id"),
            hit.get("page_no"),
            hit.get("start_sec"),
            (hit.get("text") or "").strip(),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(hit)

    return deduped


def build_citations(hits: list[dict]) -> list[dict]:
    citations = []

    deduped_hits = deduplicate_hits(hits)

    for idx, hit in enumerate(deduped_hits, start=1):
        citations.append(
            {
                "rank": idx,
                "chunk_id": hit.get("chunk_id"),
                "kb_id": hit.get("kb_id"),
                "asset_id": hit.get("asset_id"),
                "asset_type": hit.get("asset_type"),
                "source_kind": hit.get("source_kind"),
                "source_ref_id": hit.get("source_ref_id"),
                "page_no": _normalize_page_no(hit.get("page_no")),
                "start_sec": _normalize_time(hit.get("start_sec")),
                "end_sec": _normalize_time(hit.get("end_sec")),
                "bucket_name": hit.get("bucket_name") or None,
                "object_key": hit.get("object_key") or None,
                "score": float(hit.get("final_score", hit.get("score", 0.0))),
                "text": hit.get("text", ""),
            }
        )

    return citations


def _format_location(citation: dict) -> str:
    if citation["page_no"] is not None:
        return f"page={citation['page_no']}"
    if citation["start_sec"] is not None or citation["end_sec"] is not None:
        return f"time={citation['start_sec']}~{citation['end_sec']}"
    return "location=unknown"


def build_context(citations: list[dict]) -> str:
    parts = []

    for c in citations:
        location = _format_location(c)
        block = (
            f"[{c['rank']}] asset_type={c['asset_type']}; "
            f"source_kind={c['source_kind']}; "
            f"{location}; "
            f"asset_id={c['asset_id']}\n"
            f"{c['text']}"
        )
        parts.append(block)

    return "\n\n---\n\n".join(parts)


def build_prompts(query: str, citations: list[dict]) -> tuple[str, str]:
    context = build_context(citations)

    system_prompt = (
        "你是一个企业多模态知识库问答助手。\n"
        "你必须严格依据给定证据回答问题。\n"
        "如果证据不足，请明确回答“根据当前检索结果无法确认”。\n"
        "不要编造不存在的信息。\n"
        "回答时尽量简洁，并在结尾给出引用编号，例如 [1][2]。"
    )

    user_prompt = (
        f"用户问题：{query}\n\n"
        f"可用证据如下：\n{context}\n\n"
        "请基于以上证据回答。\n"
        "要求：\n"
        "1. 只能依据证据回答；\n"
        "2. 不足时明确说无法确认；\n"
        "3. 在答案末尾附引用编号。"
    )

    return system_prompt, user_prompt


def build_reasoning_summary(query: str, citations: list[dict], retrieval_result: dict) -> dict:
    primary = citations[0] if citations else None
    return {
        "query": query,
        "focus_asset_id": retrieval_result.get("focus_asset_id"),
        "hit_count": len(citations),
        "primary_asset_type": primary.get("asset_type") if primary else None,
        "primary_source_kind": primary.get("source_kind") if primary else None,
        "primary_page_no": primary.get("page_no") if primary else None,
        "primary_start_sec": primary.get("start_sec") if primary else None,
    }


def build_rag_context(query: str, top_k: int, kb_id: str | None = None) -> dict:
    retrieval_result = retrieve(query=query, top_k=top_k, kb_id=kb_id)
    citations = build_citations(retrieval_result["hits"])
    context = build_context(citations)
    system_prompt, user_prompt = build_prompts(query, citations)
    reasoning_summary = build_reasoning_summary(query, citations, retrieval_result)

    return {
        "query": query,
        "kb_id": kb_id,
        "top_k": top_k,
        "citations": citations,
        "context": context,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "query_variants": retrieval_result.get("query_variants", []),
        "focus_asset_id": retrieval_result.get("focus_asset_id"),
        "reasoning_summary": reasoning_summary,
    }