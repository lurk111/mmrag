import json
import random
from pathlib import Path

from app.services.rag import build_rag_context

INPUT_PATH = Path("data/sft/seed_cases_grounded.jsonl")
OUT_ALL = Path("data/sft/grounded_seed_all.jsonl")
OUT_TRAIN = Path("data/sft/train_grounded.jsonl")
OUT_VAL = Path("data/sft/val_grounded.jsonl")
OUT_TEST = Path("data/sft/test_grounded.jsonl")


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
    answer = case["answer"]
    top_k = case.get("top_k", 5)

    bundle = build_rag_context(query=query, top_k=top_k)

    return {
        "id": case["id"],
        "task": "grounded_qa",
        "messages": [
            {
                "role": "system",
                "content": bundle["system_prompt"],
            },
            {
                "role": "user",
                "content": bundle["user_prompt"],
            },
            {
                "role": "assistant",
                "content": answer,
            },
        ],
        "meta": {
            "query": query,
            "top_k": top_k,
            "citations": bundle["citations"],
            "source": "seed_grounded",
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


def main():
    cases = load_jsonl(INPUT_PATH)
    samples = [build_sample(case) for case in cases]

    save_jsonl(OUT_ALL, samples)

    train, val, test = split_rows(samples)
    save_jsonl(OUT_TRAIN, train)
    save_jsonl(OUT_VAL, val)
    save_jsonl(OUT_TEST, test)

    print("Built grounded SFT seed dataset.")
    print(f"all={len(samples)} train={len(train)} val={len(val)} test={len(test)}")
    print("output files:")
    print(f" - {OUT_ALL}")
    print(f" - {OUT_TRAIN}")
    print(f" - {OUT_VAL}")
    print(f" - {OUT_TEST}")


if __name__ == "__main__":
    main()