from pathlib import Path

from PIL import Image
from sqlalchemy.orm import Session

from app.models.asset import Asset
from app.models.asset_page import AssetPage
from app.models.chunk import Chunk
from app.services.ocr import ocr_image
from app.services.storage import download_object_to_path
from app.services.text_chunks import chunk_text
from app.core.config import settings


def process_image(asset: Asset, db: Session) -> dict:
    workdir = Path(settings.app_workdir) / asset.id / "image"
    workdir.mkdir(parents=True, exist_ok=True)

    suffix = Path(asset.original_filename).suffix or ".png"
    local_image = workdir / f"source{suffix}"
    download_object_to_path(asset.object_key, str(local_image))

    with Image.open(local_image) as img:
        width, height = img.size

    ocr_text = ocr_image(str(local_image))

    page_row = AssetPage(
        asset_id=asset.id,
        page_no=1,
        bucket_name=asset.bucket_name,
        object_key=asset.object_key,
        width=width,
        height=height,
        extracted_text=None,
        ocr_text=ocr_text,
    )
    db.add(page_row)
    db.flush()

    chunk_count = 0
    for seq_no, piece in enumerate(chunk_text(ocr_text), start=1):
        chunk = Chunk(
            asset_id=asset.id,
            source_kind="image_ocr",
            source_ref_id=page_row.id,
            seq_no=seq_no,
            page_no=1,
            text=piece,
            char_count=len(piece),
            bucket_name=asset.bucket_name,
            object_key=asset.object_key,
        )
        db.add(chunk)
        chunk_count += 1

    db.commit()

    return {
        "pages_created": 1,
        "chunks_created": chunk_count,
    }