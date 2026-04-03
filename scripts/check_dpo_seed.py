import json
from pathlib import Path


SPLITS = {
    "train": Path("data/dpo/train_dpo.jsonl"),
    "val": Path("data/dpo/val_dpo.jsonl"),
    "test": Path("data/dpo/test_dpo.jsonl"),
}


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise ValueError(f"{path} line {line_no} json parse error: {e}")
    return rows


def validate_row(row: dict, split: str):
    rid = row.get("id")
    if not rid:
        return f"{split}: missing id"

    for key in ["system", "user", "chosen", "rejected"]:
        value = row.get(key, "")
        if not isinstance(value, str) or not value.strip():
            return f"{split}: {rid} missing or empty {key}"

    if row["chosen"].strip() == row["rejected"].strip():
        return f"{split}: {rid} chosen and rejected are identical"

    return None


def main():
    all_ids = set()
    summary = {}

    for split, path in SPLITS.items():
        if not path.exists():
            raise FileNotFoundError(f"missing split file: {path}")

        rows = load_jsonl(path)
        errors = []

        for row in rows:
            rid = row.get("id")
            if rid in all_ids:
                errors.append(f"{split}: duplicate id -> {rid}")
            else:
                all_ids.add(rid)

            err = validate_row(row, split)
            if err:
                errors.append(err)

        summary[split] = {
            "count": len(rows),
            "errors": errors,
        }

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    total_errors = sum(len(v["errors"]) for v in summary.values())
    if total_errors > 0:
        raise SystemExit(f"DPO seed check failed with {total_errors} errors.")

    print("\nDPO seed check passed.")


if __name__ == "__main__":
    main()