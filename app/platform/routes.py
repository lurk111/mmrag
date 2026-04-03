import json
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.models.asset import Asset
from app.models.chunk import Chunk
from app.models.knowledge_base import KnowledgeBase
from app.services.health import run_health_checks
from app.services.indexing import index_chunks
from app.services.ingest import run_ingest
from app.services.rag import build_rag_context
from app.services.rag_answer import ask_with_rag
from app.services.retrieval import retrieve
from app.services.storage import build_object_key, guess_asset_type, upload_bytes

router = APIRouter(tags=["platform"])

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

DEFAULT_KB_ID = "00000000-0000-0000-0000-000000000001"


def pretty_json(data) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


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
                "kb": None,
                "assets": [],
                "search_result_json": "",
                "ask_result_json": "",
                "message": "",
                "error": f"知识库不存在: {kb_id}",
                "active_model_url": settings.qwen_infer_url,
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
            "kb": kb,
            "assets": assets,
            "search_result_json": pretty_json(search_result) if search_result else "",
            "ask_result_json": pretty_json(ask_result) if ask_result else "",
            "message": message,
            "error": error,
            "active_model_url": settings.qwen_infer_url,
        },
    )


@router.get("/platform", response_class=HTMLResponse)
def dashboard(request: Request, db: Session = Depends(get_db)):
    health = run_health_checks()
    kbs = db.query(KnowledgeBase).order_by(KnowledgeBase.created_at.asc()).all()

    kb_count = db.query(KnowledgeBase).count()
    asset_count = db.query(Asset).count()
    chunk_count = db.query(Chunk).count()

    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "health": health,
            "kbs": kbs,
            "kb_count": kb_count,
            "asset_count": asset_count,
            "chunk_count": chunk_count,
            "default_kb_id": DEFAULT_KB_ID,
            "active_model_url": settings.qwen_infer_url,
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