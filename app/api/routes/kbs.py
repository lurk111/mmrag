from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.models.asset import Asset
from app.models.ingest_job import IngestJob
from app.models.knowledge_base import KnowledgeBase
from app.schemas.asset import AssetRead
from app.schemas.kb import KnowledgeBaseCreate, KnowledgeBaseRead
from app.services.indexing import index_chunks
from app.services.ingest import run_ingest
from app.services.rag import build_rag_context
from app.services.rag_answer import ask_with_rag
from app.services.retrieval import retrieve
from app.services.storage import build_object_key, guess_asset_type, upload_bytes

router = APIRouter(tags=["knowledge-bases"])


@router.get("/kbs", response_model=list[KnowledgeBaseRead])
def list_kbs(db: Session = Depends(get_db)):
    return db.query(KnowledgeBase).order_by(KnowledgeBase.created_at.asc()).all()


@router.post("/kbs", response_model=KnowledgeBaseRead)
def create_kb(payload: KnowledgeBaseCreate, db: Session = Depends(get_db)):
    exists = db.query(KnowledgeBase).filter(KnowledgeBase.name == payload.name).first()
    if exists:
        raise HTTPException(status_code=400, detail="Knowledge base name already exists")

    kb = KnowledgeBase(
        name=payload.name,
        description=payload.description,
        is_default=False,
        status="active",
    )
    db.add(kb)
    db.commit()
    db.refresh(kb)
    return kb


@router.get("/kbs/{kb_id}", response_model=KnowledgeBaseRead)
def get_kb(kb_id: str, db: Session = Depends(get_db)):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found")
    return kb


@router.get("/kbs/{kb_id}/assets", response_model=list[AssetRead])
def list_kb_assets(kb_id: str, db: Session = Depends(get_db)):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found")

    return (
        db.query(Asset)
        .filter(Asset.kb_id == kb_id)
        .order_by(Asset.created_at.asc())
        .all()
    )


@router.post("/kbs/{kb_id}/assets/upload", response_model=AssetRead)
async def upload_asset_to_kb(
    kb_id: str,
    file: UploadFile = File(...),
    source_category: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found")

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
        kb_id=kb_id,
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


@router.post("/kbs/{kb_id}/assets/{asset_id}/ingest")
def ingest_asset_in_kb(kb_id: str, asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(Asset, asset_id)
    if not asset or asset.kb_id != kb_id:
        raise HTTPException(status_code=404, detail="Asset not found in this knowledge base")

    job = IngestJob(
        asset_id=asset.id,
        job_type="ingest",
        status="pending",
    )
    asset.status = "pending_ingest"

    db.add(job)
    db.commit()
    db.refresh(job)

    return {
        "ok": True,
        "job_id": job.id,
        "asset_id": asset.id,
        "kb_id": kb_id,
        "status": job.status,
    }


@router.post("/kbs/{kb_id}/assets/{asset_id}/process")
def process_asset_in_kb(kb_id: str, asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(Asset, asset_id)
    if not asset or asset.kb_id != kb_id:
        raise HTTPException(status_code=404, detail="Asset not found in this knowledge base")

    return run_ingest(asset_id=asset_id, db=db)


@router.post("/kbs/{kb_id}/index/assets/{asset_id}")
def index_asset_in_kb(kb_id: str, asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(Asset, asset_id)
    if not asset or asset.kb_id != kb_id:
        raise HTTPException(status_code=404, detail="Asset not found in this knowledge base")

    return index_chunks(db=db, asset_id=asset_id, kb_id=kb_id)


@router.post("/kbs/{kb_id}/index/rebuild")
def rebuild_kb_index(kb_id: str, db: Session = Depends(get_db)):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found")

    return index_chunks(db=db, kb_id=kb_id)


@router.get("/kbs/{kb_id}/search")
def kb_search(
    kb_id: str,
    query: str = Query(..., min_length=1),
    top_k: int = Query(default=5, ge=1, le=20),
    db: Session = Depends(get_db),
):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found")

    return retrieve(query=query, top_k=top_k, kb_id=kb_id)


@router.post("/kbs/{kb_id}/rag/context")
def kb_rag_context(kb_id: str, payload: dict, db: Session = Depends(get_db)):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found")

    query = payload.get("query", "")
    top_k = int(payload.get("top_k", 5))

    return build_rag_context(query=query, top_k=top_k, kb_id=kb_id)


@router.post("/kbs/{kb_id}/rag/ask")
def kb_rag_ask(kb_id: str, payload: dict, db: Session = Depends(get_db)):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found")

    query = payload.get("query", "")
    top_k = int(payload.get("top_k", 5))

    return ask_with_rag(query=query, top_k=top_k, kb_id=kb_id)