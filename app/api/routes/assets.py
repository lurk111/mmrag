from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.models.asset import Asset
from app.models.asset_page import AssetPage
from app.models.asset_segment import AssetSegment
from app.models.chunk import Chunk
from app.models.ingest_job import IngestJob
from app.schemas.asset import AssetRead
from app.schemas.ingest_job import IngestJobRead
from app.services.ingest import run_ingest
from app.services.storage import build_object_key, guess_asset_type, upload_bytes

router = APIRouter(tags=["assets"])


@router.post("/assets/upload", response_model=AssetRead)
async def upload_asset(
    file: UploadFile = File(...),
    source_category: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    asset_type = guess_asset_type(file.filename or "", file.content_type)
    object_key = build_object_key(
        asset_type=asset_type,
        original_filename=file.filename or "unknown",
        source_category=source_category,
    )

    upload_bytes(
        file_bytes=file_bytes,
        object_key=object_key,
        content_type=file.content_type,
    )

    asset = Asset(
        original_filename=file.filename or "unknown",
        content_type=file.content_type,
        asset_type=asset_type,
        source_category=source_category,
        bucket_name=settings.s3_bucket,
        object_key=object_key,
        size_bytes=len(file_bytes),
        status="uploaded",
    )

    db.add(asset)
    db.commit()
    db.refresh(asset)

    return asset


@router.get("/assets/{asset_id}", response_model=AssetRead)
def get_asset(asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(Asset, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")
    return asset


@router.post("/assets/{asset_id}/ingest", response_model=IngestJobRead)
def create_ingest_job(asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(Asset, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")

    job = IngestJob(
        asset_id=asset.id,
        job_type="ingest",
        status="pending",
    )

    asset.status = "pending_ingest"

    db.add(job)
    db.commit()
    db.refresh(job)

    return job


@router.post("/assets/{asset_id}/process")
def process_asset_now(asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(Asset, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")

    try:
        return run_ingest(asset_id, db)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/assets/{asset_id}/pages")
def list_asset_pages(asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(Asset, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")

    rows = (
        db.query(AssetPage)
        .filter(AssetPage.asset_id == asset_id)
        .order_by(AssetPage.page_no.asc())
        .all()
    )

    return {
        "count": len(rows),
        "items": [
            {
                "id": r.id,
                "page_no": r.page_no,
                "bucket_name": r.bucket_name,
                "object_key": r.object_key,
                "width": r.width,
                "height": r.height,
                "extracted_text": r.extracted_text,
                "ocr_text": r.ocr_text,
                "created_at": r.created_at,
            }
            for r in rows
        ],
    }


@router.get("/assets/{asset_id}/segments")
def list_asset_segments(asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(Asset, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")

    rows = (
        db.query(AssetSegment)
        .filter(AssetSegment.asset_id == asset_id)
        .order_by(AssetSegment.seq_no.asc())
        .all()
    )

    return {
        "count": len(rows),
        "items": [
            {
                "id": r.id,
                "segment_kind": r.segment_kind,
                "seq_no": r.seq_no,
                "start_sec": r.start_sec,
                "end_sec": r.end_sec,
                "bucket_name": r.bucket_name,
                "object_key": r.object_key,
                "transcript_text": r.transcript_text,
                "ocr_text": r.ocr_text,
                "created_at": r.created_at,
            }
            for r in rows
        ],
    }


@router.get("/assets/{asset_id}/chunks")
def list_asset_chunks(
    asset_id: str,
    limit: int = Query(default=20, ge=1, le=200),
    db: Session = Depends(get_db),
):
    asset = db.get(Asset, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")

    rows = (
        db.query(Chunk)
        .filter(Chunk.asset_id == asset_id)
        .order_by(
            Chunk.page_no.asc().nulls_last(),
            Chunk.start_sec.asc().nulls_last(),
            Chunk.seq_no.asc(),
        )
        .limit(limit)
        .all()
    )

    return {
        "count": len(rows),
        "items": [
            {
                "id": r.id,
                "source_kind": r.source_kind,
                "source_ref_id": r.source_ref_id,
                "seq_no": r.seq_no,
                "page_no": r.page_no,
                "start_sec": r.start_sec,
                "end_sec": r.end_sec,
                "char_count": r.char_count,
                "text": r.text,
                "bucket_name": r.bucket_name,
                "object_key": r.object_key,
                "created_at": r.created_at,
            }
            for r in rows
        ],
    }