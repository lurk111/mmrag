import json
from pathlib import Path
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.models.asset import Asset
from app.models.chunk import Chunk
from app.models.ingest_job import IngestJob
from app.models.knowledge_base import KnowledgeBase
from app.services.health import run_health_checks
from app.services.indexing import index_chunks
from app.services.ingest import run_ingest
from app.services.rag import build_rag_context
from app.services.rag_answer import ask_with_rag
from app.services.retrieval import retrieve
from app.services.runtime_config import get_active_model, get_model_cards, set_active_model
from app.services.storage import (
    build_object_key,
    generate_presigned_get_url,
    guess_asset_type,
    upload_bytes,
)

router = APIRouter(tags=["platform"])

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def get_kb_metrics(db: Session, kb_id: str):
    asset_count = db.query(Asset).filter(Asset.kb_id == kb_id).count()
    processed_count = db.query(Asset).filter(Asset.kb_id == kb_id, Asset.status == "processed").count()
    chunk_count = (
        db.query(Chunk)
        .join(Asset, Chunk.asset_id == Asset.id)
        .filter(Asset.kb_id == kb_id)
        .count()
    )
    return {
        "asset_count": asset_count,
        "processed_count": processed_count,
        "chunk_count": chunk_count,
    }


def build_kb_cards(db: Session):
    kbs = db.query(KnowledgeBase).order_by(KnowledgeBase.created_at.asc()).all()
    cards = []
    for kb in kbs:
        metrics = get_kb_metrics(db, kb.id)
        cards.append(
            {
                "kb": kb,
                **metrics,
            }
        )
    return cards


def preview_href(bucket_name: str | None, object_key: str | None):
    if not object_key:
        return None
    params = urlencode(
        {
            "bucket_name": bucket_name or settings.s3_bucket,
            "object_key": object_key,
        }
    )
    return f"/platform/preview?{params}"


def prepare_search_result(result: dict | None):
    if not result:
        return None

    hits = []
    for h in result.get("hits", []):
        item = dict(h)
        item["preview_href"] = preview_href(item.get("bucket_name"), item.get("object_key"))
        hits.append(item)

    out = dict(result)
    out["hits"] = hits
    return out


def prepare_ask_result(result: dict | None):
    if not result:
        return None

    citations = []
    for c in result.get("citations", []):
        item = dict(c)
        item["preview_href"] = preview_href(item.get("bucket_name"), item.get("object_key"))
        citations.append(item)

    out = dict(result)
    out["citations"] = citations
    return out


def render_kb_detail(
    request: Request,
    db: Session,
    kb_id: str,
    search_result=None,
    ask_result=None,
    message: str = "",
    error: str = "",
):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        return templates.TemplateResponse(
            "kb_detail.html",
            {
                "request": request,
                "page_title": "知识库不存在",
                "page_subtitle": "",
                "kb": None,
                "assets": [],
                "kb_metrics": {"asset_count": 0, "processed_count": 0, "chunk_count": 0},
                "search_result": None,
                "ask_result": None,
                "message": "",
                "error": f"知识库不存在: {kb_id}",
                "active_model": get_active_model(),
            },
            status_code=404,
        )

    assets = (
        db.query(Asset)
        .filter(Asset.kb_id == kb_id)
        .order_by(Asset.created_at.desc())
        .all()
    )

    return templates.TemplateResponse(
        "kb_detail.html",
        {
            "request": request,
            "page_title": f"知识库工作台 · {kb.name}",
            "page_subtitle": "上传、处理、索引、检索、问答一体化工作台",
            "kb": kb,
            "assets": assets,
            "kb_metrics": get_kb_metrics(db, kb_id),
            "search_result": prepare_search_result(search_result),
            "ask_result": prepare_ask_result(ask_result),
            "message": message,
            "error": error,
            "active_model": get_active_model(),
        },
    )


@router.get("/platform/preview")
def preview_object(object_key: str, bucket_name: str | None = None):
    if not object_key:
        raise HTTPException(status_code=400, detail="missing object_key")

    try:
        url = generate_presigned_get_url(
            object_key=object_key,
            bucket_name=bucket_name or settings.s3_bucket,
            expires_in=3600,
        )
        return RedirectResponse(url=url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"preview failed: {e}")


@router.get("/platform", response_class=HTMLResponse)
def dashboard(request: Request, db: Session = Depends(get_db)):
    health = run_health_checks()
    active_model = get_active_model()
    model_cards = get_model_cards()

    kb_count = db.query(KnowledgeBase).count()
    asset_count = db.query(Asset).count()
    chunk_count = db.query(Chunk).count()

    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "page_title": "企业知识库平台 Dashboard",
            "page_subtitle": "多知识库、多模型、多模态 RAG 平台",
            "health": health,
            "model_cards": model_cards,
            "kb_cards": build_kb_cards(db),
            "kb_count": kb_count,
            "asset_count": asset_count,
            "chunk_count": chunk_count,
            "active_model": active_model,
        },
    )


@router.post("/platform/kbs")
def create_kb(
    request: Request,
    name: str = Form(...),
    description: str = Form(""),
    db: Session = Depends(get_db),
):
    exists = db.query(KnowledgeBase).filter(KnowledgeBase.name == name).first()
    if not exists:
        kb = KnowledgeBase(
            name=name,
            description=description or None,
            is_default=False,
            status="active",
        )
        db.add(kb)
        db.commit()

    return RedirectResponse(url="/platform", status_code=303)


@router.get("/platform/models", response_class=HTMLResponse)
def models_page(request: Request):
    return templates.TemplateResponse(
        "models.html",
        {
            "request": request,
            "page_title": "模型中心",
            "page_subtitle": "查看模型状态并切换当前平台问答模型",
            "model_cards": get_model_cards(),
            "active_model": get_active_model(),
        },
    )


@router.post("/platform/models/activate")
def activate_model_page(model_key: str = Form(...)):
    set_active_model(model_key)
    return RedirectResponse(url="/platform/models", status_code=303)


@router.get("/platform/tasks", response_class=HTMLResponse)
def tasks_page(request: Request, db: Session = Depends(get_db)):
    recent_assets_rows = (
        db.query(Asset, KnowledgeBase)
        .join(KnowledgeBase, Asset.kb_id == KnowledgeBase.id)
        .order_by(Asset.created_at.desc())
        .limit(30)
        .all()
    )

    recent_assets = [{"asset": a, "kb": kb} for a, kb in recent_assets_rows]

    recent_jobs_rows = (
        db.query(IngestJob, Asset, KnowledgeBase)
        .join(Asset, IngestJob.asset_id == Asset.id)
        .join(KnowledgeBase, Asset.kb_id == KnowledgeBase.id)
        .order_by(IngestJob.created_at.desc())
        .limit(30)
        .all()
    )

    recent_jobs = [{"job": j, "asset": a, "kb": kb} for j, a, kb in recent_jobs_rows]

    return templates.TemplateResponse(
        "tasks.html",
        {
            "request": request,
            "page_title": "任务中心",
            "page_subtitle": "查看最近资产与处理任务，便于企业运维和排障",
            "recent_assets": recent_assets,
            "recent_jobs": recent_jobs,
            "active_model": get_active_model(),
        },
    )


@router.get("/platform/kbs/{kb_id}", response_class=HTMLResponse)
def kb_detail_page(request: Request, kb_id: str, db: Session = Depends(get_db)):
    return render_kb_detail(request=request, db=db, kb_id=kb_id)


@router.post("/platform/kbs/{kb_id}/upload", response_class=HTMLResponse)
async def upload_asset_page(
    request: Request,
    kb_id: str,
    file: UploadFile = File(...),
    source_category: str = Form(""),
    db: Session = Depends(get_db),
):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        return render_kb_detail(request, db, kb_id, error="知识库不存在")

    file_bytes = await file.read()
    if not file_bytes:
        return render_kb_detail(request, db, kb_id, error="上传文件为空")

    asset_type = guess_asset_type(file.filename or "", file.content_type)
    object_key = build_object_key(
        asset_type=asset_type,
        original_filename=file.filename or "unknown",
        source_category=source_category or None,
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
        source_category=source_category or None,
        bucket_name=settings.s3_bucket,
        object_key=object_key,
        size_bytes=len(file_bytes),
        status="uploaded",
    )

    db.add(asset)
    db.commit()

    return RedirectResponse(url=f"/platform/kbs/{kb_id}", status_code=303)


@router.post("/platform/kbs/{kb_id}/assets/{asset_id}/process", response_class=HTMLResponse)
def process_asset_page(
    request: Request,
    kb_id: str,
    asset_id: str,
    db: Session = Depends(get_db),
):
    asset = db.get(Asset, asset_id)
    if not asset or asset.kb_id != kb_id:
        return render_kb_detail(request, db, kb_id, error="资产不存在或不属于当前知识库")

    try:
        result = run_ingest(asset_id=asset_id, db=db)
        return render_kb_detail(request, db, kb_id, message=f"处理成功: {result}")
    except Exception as e:
        return render_kb_detail(request, db, kb_id, error=f"处理失败: {e}")


@router.post("/platform/kbs/{kb_id}/assets/{asset_id}/index", response_class=HTMLResponse)
def index_asset_page(
    request: Request,
    kb_id: str,
    asset_id: str,
    db: Session = Depends(get_db),
):
    asset = db.get(Asset, asset_id)
    if not asset or asset.kb_id != kb_id:
        return render_kb_detail(request, db, kb_id, error="资产不存在或不属于当前知识库")

    try:
        result = index_chunks(db=db, asset_id=asset_id, kb_id=kb_id)
        return render_kb_detail(request, db, kb_id, message=f"索引成功: {result}")
    except Exception as e:
        return render_kb_detail(request, db, kb_id, error=f"索引失败: {e}")


@router.post("/platform/kbs/{kb_id}/index/rebuild", response_class=HTMLResponse)
def rebuild_kb_index_page(
    request: Request,
    kb_id: str,
    db: Session = Depends(get_db),
):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        return render_kb_detail(request, db, kb_id, error="知识库不存在")

    try:
        result = index_chunks(db=db, kb_id=kb_id)
        return render_kb_detail(request, db, kb_id, message=f"知识库重建索引成功: {result}")
    except Exception as e:
        return render_kb_detail(request, db, kb_id, error=f"知识库重建索引失败: {e}")


@router.post("/platform/kbs/{kb_id}/search", response_class=HTMLResponse)
def kb_search_page(
    request: Request,
    kb_id: str,
    query: str = Form(...),
    top_k: int = Form(5),
    db: Session = Depends(get_db),
):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        return render_kb_detail(request, db, kb_id, error="知识库不存在")

    try:
        result = retrieve(query=query, top_k=top_k, kb_id=kb_id)
        return render_kb_detail(request, db, kb_id, search_result=result)
    except Exception as e:
        return render_kb_detail(request, db, kb_id, error=f"检索失败: {e}")


@router.post("/platform/kbs/{kb_id}/ask", response_class=HTMLResponse)
def kb_ask_page(
    request: Request,
    kb_id: str,
    query: str = Form(...),
    top_k: int = Form(5),
    db: Session = Depends(get_db),
):
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        return render_kb_detail(request, db, kb_id, error="知识库不存在")

    try:
        result = ask_with_rag(query=query, top_k=top_k, kb_id=kb_id)
        return render_kb_detail(request, db, kb_id, ask_result=result)
    except Exception as e:
        return render_kb_detail(request, db, kb_id, error=f"问答失败: {e}")


@router.get("/workbench", response_class=HTMLResponse)
def workbench_page(request: Request):
    return templates.TemplateResponse(
        "workbench.html",
        {
            "request": request,
            "page_title": "知识库问答工作台",
            "page_subtitle": "选择模型、选择知识库、上传入库、直接问答",
            "active_model": get_active_model(),
        },
    )

@router.get("/platform/models-data")
def models_data():
    return get_model_cards()

@router.post("/platform/kbs/{kb_id}/assets/{asset_id}/delete", response_class=HTMLResponse)
def delete_asset_page(
    request: Request,
    kb_id: str,
    asset_id: str,
    db: Session = Depends(get_db),
):
    asset = db.get(Asset, asset_id)
    if not asset or asset.kb_id != kb_id:
        return render_kb_detail(request, db, kb_id, error="资产不存在或不属于当前知识库")

    bucket_name = asset.bucket_name
    object_key = asset.object_key

    try:
        from app.services.storage import get_s3_client
        s3 = get_s3_client()
        if bucket_name and object_key:
            s3.delete_object(Bucket=bucket_name, Key=object_key)
    except Exception:
        pass

    db.delete(asset)
    db.commit()

    return render_kb_detail(
        request,
        db,
        kb_id,
        message="资产已删除。如该资产已入索引，建议重建当前知识库索引。"
    )