import re


def _extract_terms(text: str) -> set[str]:
    text = (text or "").lower()

    english_terms = re.findall(r"[a-z0-9\-\._]+", text)
    chinese_terms = re.findall(r"[\u4e00-\u9fff]{1,6}", text)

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

    if any(k in q for k in ["登录", "账号", "密码", "配置", "默认端口", "网关", "服务器"]):
        intents.add("tech_doc")

    return intents


def exact_phrase_boost(query: str, text: str) -> float:
    q = (query or "").strip().lower()
    t = (text or "").strip().lower()

    boost = 0.0

    # 中文精确短语
    phrase_candidates = [
        "默认端口",
        "账号",
        "密码",
        "登录",
        "网关",
        "服务器",
        "输入接口",
        "保修期",
        "发布日期",
        "活动地点",
    ]

    for p in phrase_candidates:
        if p in q and p in t:
            boost += 0.25

    # 英文精确短语
    if "default port" in q and "default port" in t:
        boost += 0.25
    if "chirpstack" in q.lower() and "chirpstack" in t.lower():
        boost += 0.20

    return boost


def numeric_boost(query: str, text: str) -> float:
    q_nums = re.findall(r"\b\d+\b", query or "")
    t = text or ""

    boost = 0.0
    for n in q_nums:
        if n in t:
            boost += 0.15

    # 如果 query 是端口类问题，而文档出现常见端口号，也给一点分
    if any(k in (query or "") for k in ["端口", "默认端口", "port"]):
        for n in ["8080", "1883", "1700", "80", "443"]:
            if n in t:
                boost += 0.10

    return boost


def source_boost(query: str, hit: dict) -> float:
    intents = infer_query_intents(query)

    asset_type = hit.get("asset_type") or ""
    source_kind = hit.get("source_kind") or ""
    text = (hit.get("text") or "").lower()

    boost = 0.0

    # 规格/参数问题更偏 PDF
    if "spec" in intents:
        if asset_type == "pdf" or source_kind == "pdf_page":
            boost += 0.28
        if source_kind == "image_ocr":
            boost += 0.05
        if source_kind in {"audio_segment", "video_segment"}:
            boost -= 0.05

        if "hdmi" in text or "usb-c" in text or "input ports" in text:
            boost += 0.20

    # 技术文档类问题强偏 PDF
    if "tech_doc" in intents:
        if asset_type == "pdf" or source_kind == "pdf_page":
            boost += 0.35
        if source_kind in {"audio_segment", "video_segment"}:
            boost -= 0.10

        for kw in ["chirpstack", "默认端口", "账号", "密码", "配置", "登录", "port", "admin"]:
            if kw in text:
                boost += 0.08

    # 地点类更偏 image/video OCR
    if "location" in intents:
        if source_kind == "image_ocr":
            boost += 0.20
        if source_kind == "video_segment":
            boost += 0.10
        if "nanjing" in text or "place" in text or "地点" in text:
            boost += 0.12

    # 时间类偏 image/pdf
    if "time" in intents:
        if source_kind == "image_ocr":
            boost += 0.10
        if source_kind == "pdf_page":
            boost += 0.10
        if "date" in text or "release date" in text or "日期" in text:
            boost += 0.10

    # 音频内容问题优先 audio
    if "audio" in intents:
        if source_kind == "audio_segment":
            boost += 0.25
        if source_kind == "video_segment":
            boost += 0.10

    # 视频内容问题优先 video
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
        phrase = exact_phrase_boost(query, hit.get("text", ""))
        number = numeric_boost(query, hit.get("text", ""))

        final_score = (
            dense_score
            + lexical_score * 0.45
            + rrf_score * 10.0
            + overlap * 0.30
            + boost
            + phrase
            + number
        )

        enriched = dict(hit)
        enriched["dense_score"] = dense_score
        enriched["lexical_score"] = lexical_score
        enriched["rrf_score"] = rrf_score
        enriched["keyword_overlap"] = overlap
        enriched["source_boost"] = boost
        enriched["phrase_boost"] = phrase
        enriched["numeric_boost"] = number
        enriched["final_score"] = final_score
        reranked.append(enriched)

    reranked.sort(key=lambda x: x["final_score"], reverse=True)
    return reranked[:top_k]