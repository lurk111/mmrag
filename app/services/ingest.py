from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models.asset import Asset
from app.models.asset_page import AssetPage
from app.models.asset_segment import AssetSegment
from app.models.chunk import Chunk
from app.models.ingest_job import IngestJob
from app.services.processors.audio_processor import process_audio
from app.services.processors.image_processor import process_image
from app.services.processors.pdf_processor import process_pdf
from app.services.processors.video_processor import process_video
from app.services.processors.text_processor import process_text

def _clear_old_results(asset_id: str, db: Session):
    db.query(Chunk).filter(Chunk.asset_id == asset_id).delete(synchronize_session=False)
    db.query(AssetPage).filter(AssetPage.asset_id == asset_id).delete(synchronize_session=False)
    db.query(AssetSegment).filter(AssetSegment.asset_id == asset_id).delete(synchronize_session=False)
    db.commit()


def run_ingest(asset_id: str, db: Session) -> dict:
    asset = db.get(Asset, asset_id)
    if not asset:
        raise ValueError("Asset not found")

    job = (
        db.query(IngestJob)
        .filter(IngestJob.asset_id == asset_id)
        .order_by(IngestJob.created_at.desc())
        .first()
    )

    if job is None or job.status in {"succeeded", "failed"}:
        job = IngestJob(asset_id=asset_id, job_type="ingest", status="pending")
        db.add(job)
        db.commit()
        db.refresh(job)

    asset.status = "processing"
    job.status = "running"
    job.error_message = None
    job.started_at = datetime.now(timezone.utc)
    job.finished_at = None
    db.commit()

    try:
        _clear_old_results(asset_id, db)

        if asset.asset_type == "pdf":
            result = process_pdf(asset, db)
        elif asset.asset_type == "image":
            result = process_image(asset, db)
        elif asset.asset_type == "audio":
            result = process_audio(asset, db)
        elif asset.asset_type == "video":
            result = process_video(asset, db)
        elif asset.asset_type == "text":
            result = process_text(asset, db)
        else:
            raise ValueError(f"asset_type '{asset.asset_type}' is not supported in current stage")

        asset = db.get(Asset, asset_id)
        job = db.get(IngestJob, job.id)

        asset.status = "processed"
        asset.parse_message = None
        job.status = "succeeded"
        job.finished_at = datetime.now(timezone.utc)
        db.commit()

        return {
            "ok": True,
            "asset_id": asset_id,
            "job_id": job.id,
            "asset_type": asset.asset_type,
            **result,
        }

    except Exception as e:
        db.rollback()

        asset = db.get(Asset, asset_id)
        job = db.get(IngestJob, job.id)

        if asset:
            asset.status = "failed"
            asset.parse_message = str(e)

        if job:
            job.status = "failed"
            job.error_message = str(e)
            job.finished_at = datetime.now(timezone.utc)

        db.commit()
        raise