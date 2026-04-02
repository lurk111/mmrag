from sqlalchemy.orm import Session

from app.models.asset import Asset
from app.models.asset_page import AssetPage
from app.models.chunk import Chunk
from app.models.ingest_job import IngestJob
from app.services.processors.image_processor import process_image
from app.services.processors.pdf_processor import process_pdf


def _clear_old_results(asset_id: str, db: Session):
    db.query(Chunk).filter(Chunk.asset_id == asset_id).delete(synchronize_session=False)
    db.query(AssetPage).filter(AssetPage.asset_id == asset_id).delete(synchronize_session=False)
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
    db.commit()

    try:
        _clear_old_results(asset_id, db)

        if asset.asset_type == "pdf":
            result = process_pdf(asset, db)
        elif asset.asset_type == "image":
            result = process_image(asset, db)
        else:
            raise ValueError(f"asset_type '{asset.asset_type}' is not supported in stage3A")

        asset = db.get(Asset, asset_id)
        job = db.get(IngestJob, job.id)

        asset.status = "processed"
        asset.parse_message = None
        job.status = "succeeded"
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

        db.commit()
        raise