import json
import re
from pathlib import Path

import httpx

BASE_URL = "http://127.0.0.1:6008"
INPUT_PATH = Path("data/eval/rag_eval.jsonl")
OUTPUT_PATH = Path("reports/eval/rag_eval_report.json")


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


def keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    hit = sum(1 for kw in expected_keywords if kw in (answer or ""))
    return hit / len(expected_keywords)


def main():
    cases = load_jsonl(INPUT_PATH)

    total = len(cases)
    pass_count = 0
    citation_pass = 0
    avg_keyword_recall = 0.0
    details = []

    with httpx.Client(timeout=300.0) as client:
        for case in cases:
            resp = client.post(
                f"{BASE_URL}/api/v1/rag/ask",
                json={"query": case["query"], "top_k": 5},
            )
            resp.raise_for_status()
            data = resp.json()

            answer = data.get("answer", "")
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

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()