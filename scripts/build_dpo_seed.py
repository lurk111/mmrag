import json
import random
from collections import Counter
from pathlib import Path

from app.services.rag import build_rag_context

INPUT_PATH = Path("data/dpo/seed_cases_dpo.jsonl")

OUT_ALL = Path("data/dpo/dpo_seed_all.jsonl")
OUT_TRAIN = Path("data/dpo/train_dpo.jsonl")
OUT_VAL = Path("data/dpo/val_dpo.jsonl")
OUT_TEST = Path("data/dpo/test_dpo.jsonl")

REPORT_PATH = Path("reports/dpo/dpo_seed_report.json")


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_sample(case: dict) -> dict:
    query = case["query"]
    top_k = case.get("top_k", 5)

    bundle = build_rag_context(query=query, top_k=top_k)

    return {
        "id": case["id"],
        "task": "grounded_dpo",
        "system": bundle["system_prompt"],
        "user": bundle["user_prompt"],
        "chosen": case["chosen"],
        "rejected": case["rejected"],
        "meta": {
            "query": query,
            "top_k": top_k,
            "citations": bundle["citations"],
            "source": "seed_dpo",
        },
    }


def split_rows(rows: list[dict]):
    rnd = random.Random(42)
    rows = rows[:]
    rnd.shuffle(rows)

    n = len(rows)
    n_train = max(1, int(n * 0.75))
    n_val = max(1, int(n * 0.125))
    n_test = n - n_train - n_val

    if n_test <= 0:
        n_test = 1
        n_train = max(1, n_train - 1)

    train = rows[:n_train]
    val = rows[n_train:n_train + n_val]
    test = rows[n_train + n_val:]

    return train, val, test


def build_report(split_rows: dict[str, list[dict]]):
    report = {
        "splits": {},
        "total_samples": 0,
    }

    for split, rows in split_rows.items():
        task_counter = Counter()
        refusal_like = 0
        citation_like = 0

        for row in rows:
            task_counter[row.get("task", "unknown")] += 1

            chosen = row.get("chosen", "")
            if "无法确认" in chosen or "无法判断" in chosen:
                refusal_like += 1

            if "[" in chosen and "]" in chosen:
                citation_like += 1

        report["splits"][split] = {
            "count": len(rows),
            "task_counter": dict(task_counter),
            "refusal_like_count": refusal_like,
            "citation_like_count": citation_like,
        }
        report["total_samples"] += len(rows)

    return report


def main():
    cases = load_jsonl(INPUT_PATH)
    samples = [build_sample(case) for case in cases]

    save_jsonl(OUT_ALL, samples)

    train, val, test = split_rows(samples)
    save_jsonl(OUT_TRAIN, train)
    save_jsonl(OUT_VAL, val)
    save_jsonl(OUT_TEST, test)

    report = build_report({
        "train": train,
        "val": val,
        "test": test,
    })
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Built DPO seed dataset successfully.")
    print(f"all={len(samples)} train={len(train)} val={len(val)} test={len(test)}")
    print("output files:")
    print(f" - {OUT_ALL}")
    print(f" - {OUT_TRAIN}")
    print(f" - {OUT_VAL}")
    print(f" - {OUT_TEST}")
    print(f"report: {REPORT_PATH}")


if __name__ == "__main__":
    main()