from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services.indexing import index_chunks
from app.services.milvus_store import ensure_chunks_collection

router = APIRouter(tags=["indexing"])


@router.post("/index/chunks/init")
def init_chunks_index(drop_old: bool = Query(default=False)):
    collection = ensure_chunks_collection(drop_old=drop_old)
    return {
        "ok": True,
        "collection_name": collection.name,
    }


@router.post("/index/chunks/rebuild")
def rebuild_chunks_index(
    drop_old: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    ensure_chunks_collection(drop_old=drop_old)
    return index_chunks(db=db, asset_id=None)


@router.post("/index/assets/{asset_id}")
def index_asset_chunks(asset_id: str, db: Session = Depends(get_db)):
    return index_chunks(db=db, asset_id=asset_id)