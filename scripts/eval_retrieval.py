import json
from pathlib import Path

import httpx

BASE_URL = "http://127.0.0.1:6008"
INPUT_PATH = Path("data/eval/retrieval_eval.jsonl")
OUTPUT_PATH = Path("reports/eval/retrieval_eval_report.json")


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def is_relevant(hit: dict, case: dict) -> bool:
    text = hit.get("text", "") or ""
    asset_type = hit.get("asset_type")
    source_kind = hit.get("source_kind")

    expected_asset_type = case.get("expected_asset_type")
    expected_source_kind = case.get("expected_source_kind")
    expected_text_contains = case.get("expected_text_contains", [])

    if expected_asset_type and asset_type != expected_asset_type:
        return False

    if expected_source_kind and source_kind != expected_source_kind:
        return False

    for kw in expected_text_contains:
        if kw not in text:
            return False

    return True


def first_relevant_rank(hits: list[dict], case: dict):
    for idx, hit in enumerate(hits, start=1):
        if is_relevant(hit, case):
            return idx
    return None


def main():
    cases = load_jsonl(INPUT_PATH)

    total = len(cases)
    hit1 = 0
    hit3 = 0
    hit5 = 0
    mrr = 0.0
    details = []

    with httpx.Client(timeout=60.0) as client:
        for case in cases:
            resp = client.get(
                f"{BASE_URL}/api/v1/search",
                params={"query": case["query"], "top_k": 5},
            )
            resp.raise_for_status()
            data = resp.json()

            hits = data.get("hits", [])
            rank = first_relevant_rank(hits, case)

            if rank == 1:
                hit1 += 1
            if rank is not None and rank <= 3:
                hit3 += 1
            if rank is not None and rank <= 5:
                hit5 += 1
                mrr += 1.0 / rank

            details.append(
                {
                    "id": case["id"],
                    "query": case["query"],
                    "first_relevant_rank": rank,
                    "top_hit_text": hits[0]["text"] if hits else None,
                    "top_hit_asset_type": hits[0]["asset_type"] if hits else None,
                    "top_hit_source_kind": hits[0]["source_kind"] if hits else None,
                }
            )

    report = {
        "total": total,
        "hit@1": hit1 / total if total else 0.0,
        "hit@3": hit3 / total if total else 0.0,
        "hit@5": hit5 / total if total else 0.0,
        "mrr": mrr / total if total else 0.0,
        "details": details,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()