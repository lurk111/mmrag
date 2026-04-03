import argparse
import json
import re
from pathlib import Path

import httpx


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def has_citation(answer: str) -> bool:
    return bool(re.search(r"\[\d+\]", answer or ""))


def is_refusal(answer: str) -> bool:
    if not answer:
        return True
    refusal_keywords = [
        "无法确认",
        "无法判断",
        "未找到",
        "不知道",
        "没有相关信息",
    ]
    return any(k in answer for k in refusal_keywords)


def normalize_answer(text: str) -> str:
    text = (text or "").strip().lower()

    text = text.replace("南京", "nanjing")
    text = text.replace("2025年8月22日", "2025-08-22")
    text = text.replace("12个月", "12 months")
    text = text.replace("语音识别管道", "speech recognition pipeline")
    text = text.replace("音频语音识别管道", "speech recognition pipeline")

    return text


def keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0

    ans = normalize_answer(answer)
    hits = 0
    for kw in expected_keywords:
        if normalize_answer(kw) in ans:
            hits += 1

    return hits / len(expected_keywords)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-url", default="http://127.0.0.1:6008")
    parser.add_argument("--infer-url", default="http://127.0.0.1:6010/generate")
    parser.add_argument("--input", default="data/eval/rag_eval.jsonl")
    parser.add_argument("--output", default="reports/eval/rag_eval_sft_report.json")
    args = parser.parse_args()

    cases = load_jsonl(Path(args.input))

    total = len(cases)
    pass_count = 0
    citation_pass = 0
    avg_keyword_recall = 0.0
    details = []

    with httpx.Client(timeout=300.0) as client:
        for case in cases:
            ctx_resp = client.post(
                f"{args.main_url}/api/v1/rag/context",
                json={"query": case["query"], "top_k": 5},
            )
            ctx_resp.raise_for_status()
            ctx = ctx_resp.json()

            infer_resp = client.post(
                args.infer_url,
                json={
                    "system_prompt": ctx["system_prompt"],
                    "user_prompt": ctx["user_prompt"],
                    "max_new_tokens": 256,
                    "temperature": 0.1,
                    "top_p": 0.9,
                },
            )
            infer_resp.raise_for_status()
            infer = infer_resp.json()

            answer = infer.get("answer", "")
            expected_answer_contains = case.get("expected_answer_contains", [])
            should_have_citation = case.get("should_have_citation", True)
            should_not_refuse = case.get("should_not_refuse", True)

            recall = keyword_recall(answer, expected_answer_contains)
            avg_keyword_recall += recall

            citation_ok = has_citation(answer) if should_have_citation else True
            if citation_ok:
                citation_pass += 1

            refusal_ok = (not is_refusal(answer)) if should_not_refuse else is_refusal(answer)

            case_pass = (recall >= 1.0) and citation_ok and refusal_ok
            if case_pass:
                pass_count += 1

            details.append(
                {
                    "id": case["id"],
                    "query": case["query"],
                    "answer": answer,
                    "keyword_recall": recall,
                    "citation_ok": citation_ok,
                    "refusal_ok": refusal_ok,
                    "pass": case_pass,
                }
            )

    report = {
        "total": total,
        "pass_rate": pass_count / total if total else 0.0,
        "citation_pass_rate": citation_pass / total if total else 0.0,
        "avg_keyword_recall": avg_keyword_recall / total if total else 0.0,
        "details": details,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()