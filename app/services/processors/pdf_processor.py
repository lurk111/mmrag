from pathlib import Path

import fitz
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.asset import Asset
from app.models.asset_page import AssetPage
from app.models.chunk import Chunk
from app.services.ocr import ocr_image
from app.services.storage import download_object_to_path, upload_file
from app.services.text_chunks import chunk_text


def process_pdf(asset: Asset, db: Session) -> dict:
    workdir = Path(settings.app_workdir) / asset.id / "pdf"
    workdir.mkdir(parents=True, exist_ok=True)

    local_pdf = workdir / "source.pdf"
    download_object_to_path(asset.object_key, str(local_pdf))

    doc = fitz.open(str(local_pdf))

    page_count = 0
    chunk_count = 0

    for page_idx, page in enumerate(doc, start=1):
        extracted_text = (page.get_text("text") or "").strip()

        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        local_page_image = workdir / f"page_{page_idx:04d}.png"
        pix.save(str(local_page_image))

        page_object_key = f"processed/pdf_pages/{asset.id}/page_{page_idx:04d}.png"
        upload_file(str(local_page_image), page_object_key, content_type="image/png")

        ocr_text = ocr_image(str(local_page_image))

        page_row = AssetPage(
            asset_id=asset.id,
            page_no=page_idx,
            bucket_name=settings.s3_bucket,
            object_key=page_object_key,
            width=pix.width,
            height=pix.height,
            extracted_text=extracted_text,
            ocr_text=ocr_text,
        )
        db.add(page_row)
        db.flush()

        merged_text = extracted_text or ocr_text
        if extracted_text and ocr_text and ocr_text not in extracted_text:
            merged_text = extracted_text + "\n" + ocr_text

        for seq_no, piece in enumerate(chunk_text(merged_text), start=1):
            chunk = Chunk(
                asset_id=asset.id,
                source_kind="pdf_page",
                source_ref_id=page_row.id,
                seq_no=seq_no,
                page_no=page_idx,
                text=piece,
                char_count=len(piece),
                bucket_name=settings.s3_bucket,
                object_key=page_object_key,
            )
            db.add(chunk)
            chunk_count += 1

        page_count += 1

    db.commit()

    return {
        "pages_created": page_count,
        "chunks_created": chunk_count,
    }