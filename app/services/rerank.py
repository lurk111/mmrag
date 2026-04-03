import re


def _extract_terms(text: str) -> set[str]:
    text = (text or "").lower()

    english_terms = re.findall(r"[a-z0-9\-\._]+", text)
    chinese_terms = re.findall(r"[\u4e00-\u9fff]{1,4}", text)

    return set(english_terms + chinese_terms)


def keyword_overlap(query: str, text: str) -> float:
    q_terms = _extract_terms(query)
    t_terms = _extract_terms(text)

    if not q_terms or not t_terms:
        return 0.0

    inter = q_terms & t_terms
    return len(inter) / max(len(q_terms), 1)


def infer_query_intents(query: str) -> set[str]:
    q = query or ""
    intents = set()

    if any(k in q for k in ["输入接口", "接口", "端口", "连接方式", "参数", "规格"]):
        intents.add("spec")

    if any(k in q for k in ["地点", "在哪里", "位置", "地址"]):
        intents.add("location")

    if any(k in q for k in ["时间", "日期", "什么时候", "发布日"]):
        intents.add("time")

    if any(k in q for k in ["音频", "说", "提到", "讲了", "测试什么"]):
        intents.add("audio")

    if any(k in q for k in ["视频", "画面", "展示", "演示", "关键帧"]):
        intents.add("video")

    return intents


def source_boost(query: str, hit: dict) -> float:
    intents = infer_query_intents(query)

    asset_type = hit.get("asset_type") or ""
    source_kind = hit.get("source_kind") or ""
    text = (hit.get("text") or "").lower()

    boost = 0.0

    if "spec" in intents:
        if asset_type == "pdf" or source_kind == "pdf_page":
            boost += 0.20
        if source_kind == "image_ocr":
            boost += 0.06
        if source_kind in {"audio_segment", "video_segment"}:
            boost -= 0.03
        if "hdmi" in text or "usb-c" in text or "input ports" in text:
            boost += 0.18

    if "location" in intents:
        if source_kind == "image_ocr":
            boost += 0.20
        if source_kind == "video_segment":
            boost += 0.10
        if "nanjing" in text or "place" in text or "地点" in text:
            boost += 0.12

    if "time" in intents:
        if source_kind == "image_ocr":
            boost += 0.10
        if source_kind == "pdf_page":
            boost += 0.10
        if "date" in text or "release date" in text or "日期" in text:
            boost += 0.10

    if "audio" in intents:
        if source_kind == "audio_segment":
            boost += 0.25
        if source_kind == "video_segment":
            boost += 0.10

    if "video" in intents:
        if source_kind == "video_segment":
            boost += 0.25

    return boost


def rerank_hits(query: str, hits: list[dict], top_k: int) -> list[dict]:
    reranked = []

    for hit in hits:
        dense_score = float(hit.get("dense_score", hit.get("score", 0.0)))
        lexical_score = float(hit.get("lexical_score", 0.0))
        rrf_score = float(hit.get("rrf_score", 0.0))
        overlap = keyword_overlap(query, hit.get("text", ""))
        boost = source_boost(query, hit)

        final_score = (
            dense_score
            + lexical_score * 0.35
            + rrf_score * 10.0
            + overlap * 0.25
            + boost
        )

        enriched = dict(hit)
        enriched["dense_score"] = dense_score
        enriched["lexical_score"] = lexical_score
        enriched["rrf_score"] = rrf_score
        enriched["keyword_overlap"] = overlap
        enriched["source_boost"] = boost
        enriched["final_score"] = final_score
        reranked.append(enriched)

    reranked.sort(key=lambda x: x["final_score"], reverse=True)
    return reranked[:top_k]