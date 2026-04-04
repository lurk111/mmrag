from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.models.asset import Asset
from app.models.chunk import Chunk
from app.models.knowledge_base import KnowledgeBase
from app.schemas.kb import KnowledgeBaseRead
from app.schemas.workbench import (
    WorkbenchAskRequest,
    WorkbenchConfigResponse,
    WorkbenchKBCreate,
    WorkbenchKBStatusResponse,
)
from app.services.indexing import index_chunks
from app.services.ingest import run_ingest
from app.services.rag_answer import ask_with_rag
from app.services.runtime_config import get_active_model, get_model_cards, set_active_model
from app.services.storage import build_object_key, get_s3_client, guess_asset_type, upload_bytes

router = APIRouter(tags=["workbench"])


def get_kb_status_data(db: Session, kb_id: str):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found")

    assets = (
        db.query(Asset)
        .filter(Asset.kb_id == kb_id)
        .order_by(Asset.created_at.desc())
        .all()
    )

    asset_count = len(assets)
    processed_count = sum(1 for a in assets if a.status == "processed")
    indexed_count = sum(1 for a in assets if a.index_status == "indexed")
    pending_count = sum(1 for a in assets if a.status in {"uploaded", "pending_ingest", "processing"})
    not_indexed_count = sum(1 for a in assets if a.index_status != "indexed")

    chunk_count = (
        db.query(Chunk)
        .join(Asset, Chunk.asset_id == Asset.id)
        .filter(Asset.kb_id == kb_id)
        .count()
    )

    recent_assets = [
        {
            "id": a.id,
            "original_filename": a.original_filename,
            "asset_type": a.asset_type,
            "source_category": a.source_category,
            "status": a.status,
            "index_status": a.index_status,
            "created_at": str(a.created_at),
            "bucket_name": a.bucket_name,
            "object_key": a.object_key,
        }
        for a in assets[:8]
    ]

    # 关键修复：只要已有 indexed 资产并且 chunk_count > 0，就允许问答
    is_ready = indexed_count > 0 and chunk_count > 0

    if asset_count == 0:
        ready_message = "当前知识库为空，请先上传文件。"
    elif is_ready and pending_count > 0:
        ready_message = "当前知识库可问答，但仍有部分文件正在处理或未索引。"
    elif is_ready:
        ready_message = "当前知识库已就绪，可以稳定问答。"
    else:
        ready_message = "当前知识库还没有完成可检索内容的入库，请先上传并入库。"

    return {
        "kb_id": kb.id,
        "kb_name": kb.name,
        "is_ready": is_ready,
        "ready_message": ready_message,
        "asset_count": asset_count,
        "processed_count": processed_count,
        "indexed_count": indexed_count,
        "pending_count": pending_count,
        "not_indexed_count": not_indexed_count,
        "chunk_count": chunk_count,
        "recent_assets": recent_assets,
    }


@router.get("/workbench/config", response_model=WorkbenchConfigResponse)
def workbench_config():
    model = get_active_model()
    return WorkbenchConfigResponse(
        active_model_key=model["key"],
        active_model_label=model["label"],
        active_model_url=model["url"],
    )


@router.get("/workbench/models")
def workbench_models():
    return get_model_cards()


@router.post("/workbench/active-model")
def workbench_set_active_model(payload: dict):
    model_key = payload.get("model_key")
    if not model_key:
        raise HTTPException(status_code=400, detail="missing model_key")

    try:
        set_active_model(model_key)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    model = get_active_model()
    return {
        "ok": True,
        "active_model_key": model["key"],
        "active_model_label": model["label"],
        "active_model_url": model["url"],
    }


@router.get("/workbench/kbs", response_model=list[KnowledgeBaseRead])
def workbench_list_kbs(db: Session = Depends(get_db)):
    return db.query(KnowledgeBase).order_by(KnowledgeBase.created_at.asc()).all()


@router.get("/workbench/kbs-with-status")
def workbench_kbs_with_status(db: Session = Depends(get_db)):
    kbs = db.query(KnowledgeBase).order_by(KnowledgeBase.created_at.asc()).all()
    return [get_kb_status_data(db, kb.id) for kb in kbs]


@router.post("/workbench/kbs", response_model=KnowledgeBaseRead)
def workbench_create_kb(payload: WorkbenchKBCreate, db: Session = Depends(get_db)):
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


@router.get("/workbench/kbs/{kb_id}/status", response_model=WorkbenchKBStatusResponse)
def workbench_kb_status(kb_id: str, db: Session = Depends(get_db)):
    return WorkbenchKBStatusResponse(**get_kb_status_data(db, kb_id))


@router.post("/workbench/upload-and-ingest")
async def upload_and_ingest(
    kb_id: str = Form(...),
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
        index_status="not_indexed",
    )
    db.add(asset)
    db.commit()
    db.refresh(asset)

    process_result = run_ingest(asset_id=asset.id, db=db)
    index_result = index_chunks(db=db, asset_id=asset.id, kb_id=kb_id)

    return {
        "ok": True,
        "kb_id": kb_id,
        "asset_id": asset.id,
        "asset_type": asset.asset_type,
        "filename": asset.original_filename,
        "process_result": process_result,
        "index_result": index_result,
        "kb_status": get_kb_status_data(db, kb_id),
    }


@router.post("/workbench/assets/{asset_id}/delete")
def delete_asset_from_workbench(asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(Asset, asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")

    kb_id = asset.kb_id
    bucket_name = asset.bucket_name
    object_key = asset.object_key

    try:
        s3 = get_s3_client()
        if bucket_name and object_key:
            s3.delete_object(Bucket=bucket_name, Key=object_key)
    except Exception:
        pass

    db.delete(asset)
    db.commit()

    return {
        "ok": True,
        "deleted_asset_id": asset_id,
        "kb_id": kb_id,
        "message": "资产已删除。如该资产已入索引，建议重建当前知识库索引。"
    }


@router.post("/workbench/ask")
def workbench_ask(payload: WorkbenchAskRequest, db: Session = Depends(get_db)):
    kb = db.get(KnowledgeBase, payload.kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found")

    kb_status = get_kb_status_data(db, payload.kb_id)
    if not kb_status["is_ready"]:
        raise HTTPException(
            status_code=400,
            detail="当前知识库尚未 ready，请先完成上传入库并确保索引完成。",
        )

    result = ask_with_rag(
        query=payload.query,
        top_k=payload.top_k,
        kb_id=payload.kb_id,
    )

    result["kb_status"] = kb_status
    return result