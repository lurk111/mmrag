import json
import random
from pathlib import Path

from app.db.session import SessionLocal
from app.models.asset import Asset
from app.models.asset_page import AssetPage
from app.models.asset_segment import AssetSegment
from app.services.storage import download_object_to_path

PROJECT_ROOT = Path(".").resolve()

INPUT_PATH = Path("data/sft/seed_cases_multimodal.jsonl")
OUT_ALL = Path("data/sft/multimodal_seed_all.jsonl")
OUT_TRAIN = Path("data/sft/train_multimodal.jsonl")
OUT_VAL = Path("data/sft/val_multimodal.jsonl")
OUT_TEST = Path("data/sft/test_multimodal.jsonl")

MM_INPUT_DIR = Path("data/sft/mm_inputs")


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


def ensure_local_copy(object_key: str, relative_path: str):
    local_path = PROJECT_ROOT / relative_path
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if not local_path.exists():
        download_object_to_path(object_key, str(local_path))
    return relative_path


def resolve_resources():
    db = SessionLocal()
    try:
        resources = {}

        # 1) poster image
        poster_asset = (
            db.query(Asset)
            .filter(Asset.asset_type == "image")
            .order_by(Asset.created_at.asc())
            .first()
        )
        if poster_asset:
            poster_rel = str(MM_INPUT_DIR / "poster_image.png")
            ensure_local_copy(poster_asset.object_key, poster_rel)
            resources["POSTER_IMAGE"] = {
                "image_path": poster_rel,
                "asset_id": poster_asset.id,
                "asset_type": poster_asset.asset_type,
                "bucket_name": poster_asset.bucket_name,
                "object_key": poster_asset.object_key,
            }

        # 2) pdf page 1 / 2
        pdf_pages = (
            db.query(AssetPage, Asset)
            .join(Asset, AssetPage.asset_id == Asset.id)
            .filter(Asset.asset_type == "pdf")
            .order_by(AssetPage.page_no.asc())
            .all()
        )

        for page_row, asset in pdf_pages:
            if page_row.page_no == 1:
                rel = str(MM_INPUT_DIR / "pdf_page_0001.png")
                ensure_local_copy(page_row.object_key, rel)
                resources["PDF_PAGE_1"] = {
                    "image_path": rel,
                    "asset_id": asset.id,
                    "asset_type": asset.asset_type,
                    "bucket_name": page_row.bucket_name,
                    "object_key": page_row.object_key,
                    "page_no": page_row.page_no,
                }

            if page_row.page_no == 2:
                rel = str(MM_INPUT_DIR / "pdf_page_0002.png")
                ensure_local_copy(page_row.object_key, rel)
                resources["PDF_PAGE_2"] = {
                    "image_path": rel,
                    "asset_id": asset.id,
                    "asset_type": asset.asset_type,
                    "bucket_name": page_row.bucket_name,
                    "object_key": page_row.object_key,
                    "page_no": page_row.page_no,
                }

        # 3) first video keyframe
        video_seg = (
            db.query(AssetSegment, Asset)
            .join(Asset, AssetSegment.asset_id == Asset.id)
            .filter(
                Asset.asset_type == "video",
                AssetSegment.object_key.isnot(None)
            )
            .order_by(AssetSegment.seq_no.asc())
            .first()
        )

        if video_seg:
            seg_row, asset = video_seg
            rel = str(MM_INPUT_DIR / "video_keyframe_0001.jpg")
            ensure_local_copy(seg_row.object_key, rel)
            resources["VIDEO_KEYFRAME_1"] = {
                "image_path": rel,
                "asset_id": asset.id,
                "asset_type": asset.asset_type,
                "bucket_name": seg_row.bucket_name,
                "object_key": seg_row.object_key,
                "start_sec": seg_row.start_sec,
                "end_sec": seg_row.end_sec,
            }

        return resources
    finally:
        db.close()


def build_sample(case: dict, resources: dict) -> dict:
    resource_name = case["resource"]
    if resource_name not in resources:
        raise ValueError(f"resource not found: {resource_name}")

    resource = resources[resource_name]

    return {
        "id": case["id"],
        "task": "multimodal_vl_qa",
        "images": [resource["image_path"]],
        "messages": [
            {
                "role": "user",
                "content": case["instruction"],
            },
            {
                "role": "assistant",
                "content": case["answer"],
            },
        ],
        "meta": {
            "resource": resource_name,
            "asset_id": resource.get("asset_id"),
            "asset_type": resource.get("asset_type"),
            "bucket_name": resource.get("bucket_name"),
            "object_key": resource.get("object_key"),
            "page_no": resource.get("page_no"),
            "start_sec": resource.get("start_sec"),
            "end_sec": resource.get("end_sec"),
            "source": "seed_multimodal",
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
    MM_INPUT_DIR.mkdir(parents=True, exist_ok=True)

    resources = resolve_resources()
    print("resolved resources:", list(resources.keys()))

    cases = load_jsonl(INPUT_PATH)
    samples = [build_sample(case, resources) for case in cases]

    save_jsonl(OUT_ALL, samples)

    train, val, test = split_rows(samples)
    save_jsonl(OUT_TRAIN, train)
    save_jsonl(OUT_VAL, val)
    save_jsonl(OUT_TEST, test)

    print("Built multimodal SFT seed dataset.")
    print(f"all={len(samples)} train={len(train)} val={len(val)} test={len(test)}")
    print("output files:")
    print(f" - {OUT_ALL}")
    print(f" - {OUT_TRAIN}")
    print(f" - {OUT_VAL}")
    print(f" - {OUT_TEST}")


if __name__ == "__main__":
    main()