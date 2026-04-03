import json
import random
from collections import Counter
from pathlib import Path


SPLITS = ["train", "val", "test"]

GROUND_FILES = {
    "train": Path("data/sft/train_grounded.jsonl"),
    "val": Path("data/sft/val_grounded.jsonl"),
    "test": Path("data/sft/test_grounded.jsonl"),
}

MM_FILES = {
    "train": Path("data/sft/train_multimodal.jsonl"),
    "val": Path("data/sft/val_multimodal.jsonl"),
    "test": Path("data/sft/test_multimodal.jsonl"),
}

OUT_FILES = {
    "train": Path("data/sft/train_sft_seed_mix.jsonl"),
    "val": Path("data/sft/val_sft_seed_mix.jsonl"),
    "test": Path("data/sft/test_sft_seed_mix.jsonl"),
}

REPORT_PATH = Path("reports/sft/sft_seed_mix_report.json")


def load_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows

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


def normalize_sample(sample: dict, dataset_source: str) -> dict:
    out = dict(sample)

    if "messages" not in out:
        raise ValueError(f"sample missing messages: {out.get('id')}")

    if "images" not in out:
        out["images"] = []

    if out["images"] is None:
        out["images"] = []

    if "meta" not in out or out["meta"] is None:
        out["meta"] = {}

    out["meta"]["dataset_source"] = dataset_source

    return out


def build_report(split_rows: dict[str, list[dict]]):
    report = {
        "splits": {},
        "total_samples": 0,
    }

    for split, rows in split_rows.items():
        source_counter = Counter()
        task_counter = Counter()
        multimodal_count = 0
        text_only_count = 0

        for row in rows:
            meta = row.get("meta", {})
            source_counter[meta.get("dataset_source", "unknown")] += 1
            task_counter[row.get("task", "unknown")] += 1

            if row.get("images"):
                multimodal_count += 1
            else:
                text_only_count += 1

        report["splits"][split] = {
            "count": len(rows),
            "source_counter": dict(source_counter),
            "task_counter": dict(task_counter),
            "multimodal_count": multimodal_count,
            "text_only_count": text_only_count,
        }
        report["total_samples"] += len(rows)

    return report


def main():
    rnd = random.Random(42)
    split_rows = {}

    for split in SPLITS:
        grounded = [
            normalize_sample(x, "grounded_seed")
            for x in load_jsonl(GROUND_FILES[split])
        ]
        multimodal = [
            normalize_sample(x, "multimodal_seed")
            for x in load_jsonl(MM_FILES[split])
        ]

        merged = grounded + multimodal
        rnd.shuffle(merged)

        split_rows[split] = merged
        save_jsonl(OUT_FILES[split], merged)

    report = build_report(split_rows)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Merged SFT seed datasets successfully.")
    for split in SPLITS:
        print(f"{split}: {len(split_rows[split])} -> {OUT_FILES[split]}")
    print(f"report: {REPORT_PATH}")


if __name__ == "__main__":
    main()