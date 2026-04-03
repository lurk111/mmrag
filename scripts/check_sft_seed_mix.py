import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(".").resolve()

SPLITS = {
    "train": Path("data/sft/train_sft_seed_mix.jsonl"),
    "val": Path("data/sft/val_sft_seed_mix.jsonl"),
    "test": Path("data/sft/test_sft_seed_mix.jsonl"),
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


def resolve_image_path(img: str) -> Path:
    p = Path(img)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def validate_messages(row: dict, split: str):
    rid = row.get("id", "<unknown>")
    messages = row.get("messages")

    if not isinstance(messages, list) or len(messages) < 2:
        return f"{split}: {rid} invalid messages"

    roles = [m.get("role") for m in messages]

    # 允许两种格式：
    # 1) user -> assistant
    # 2) system -> user -> assistant
    if roles[0] == "system":
        if len(messages) < 3:
            return f"{split}: {rid} system-first sample must have at least 3 messages"
        if roles[1] != "user":
            return f"{split}: {rid} second message role must be user when first is system"
        if roles[-1] != "assistant":
            return f"{split}: {rid} last message role must be assistant"
        assistant_text = messages[-1].get("content", "")
    else:
        if roles[0] != "user":
            return f"{split}: {rid} first message role must be user or system"
        if roles[-1] != "assistant":
            return f"{split}: {rid} last message role must be assistant"
        assistant_text = messages[-1].get("content", "")

    if not isinstance(assistant_text, str) or not assistant_text.strip():
        return f"{split}: {rid} empty assistant content"

    return None


def validate_row(row: dict, split: str):
    rid = row.get("id")
    if not rid:
        return f"{split}: missing id"

    err = validate_messages(row, split)
    if err:
        return err

    images = row.get("images", [])
    if images is None:
        images = []

    if not isinstance(images, list):
        return f"{split}: {rid} images must be a list"

    for img in images:
        img_path = resolve_image_path(img)
        if not img_path.exists():
            return f"{split}: {rid} image path not found -> {img}"

    return None


def main():
    all_ids = set()
    summary = {}

    for split, path in SPLITS.items():
        if not path.exists():
            raise FileNotFoundError(f"missing split file: {path}")

        rows = load_jsonl(path)

        errors = []
        task_counter = Counter()
        source_counter = Counter()
        mm_count = 0
        txt_count = 0

        for row in rows:
            rid = row["id"]

            if rid in all_ids:
                errors.append(f"{split}: duplicate id -> {rid}")
            else:
                all_ids.add(rid)

            err = validate_row(row, split)
            if err:
                errors.append(err)

            task_counter[row.get("task", "unknown")] += 1
            source_counter[row.get("meta", {}).get("dataset_source", "unknown")] += 1

            if row.get("images"):
                mm_count += 1
            else:
                txt_count += 1

        summary[split] = {
            "count": len(rows),
            "multimodal_count": mm_count,
            "text_only_count": txt_count,
            "task_counter": dict(task_counter),
            "source_counter": dict(source_counter),
            "errors": errors,
        }

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    all_errors = sum(len(v["errors"]) for v in summary.values())
    if all_errors > 0:
        raise SystemExit(f"SFT mix check failed with {all_errors} errors.")

    print("\nSFT mix check passed.")


if __name__ == "__main__":
    main()