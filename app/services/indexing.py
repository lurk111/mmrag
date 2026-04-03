from sqlalchemy.orm import Session

from app.models.asset import Asset
from app.models.chunk import Chunk
from app.services.embedding import get_embedder
from app.services.milvus_store import ensure_chunks_collection, upsert_chunk_documents


def _build_doc(chunk: Chunk, asset: Asset) -> dict:
    return {
        "chunk_id": chunk.id,
        "kb_id": asset.kb_id,
        "asset_id": chunk.asset_id,
        "asset_type": asset.asset_type,
        "source_kind": chunk.source_kind or "",
        "source_ref_id": chunk.source_ref_id or "",
        "page_no": int(chunk.page_no) if chunk.page_no is not None else -1,
        "start_sec": float(chunk.start_sec) if chunk.start_sec is not None else -1.0,
        "end_sec": float(chunk.end_sec) if chunk.end_sec is not None else -1.0,
        "bucket_name": chunk.bucket_name or "",
        "object_key": chunk.object_key or "",
        "text": chunk.text or "",
    }


def index_chunks(db: Session, asset_id: str | None = None, kb_id: str | None = None, batch_size: int = 16) -> dict:
    query = db.query(Chunk, Asset).join(Asset, Chunk.asset_id == Asset.id)

    if asset_id:
        query = query.filter(Chunk.asset_id == asset_id)

    if kb_id:
        query = query.filter(Asset.kb_id == kb_id)

    rows = query.order_by(Chunk.created_at.asc()).all()

    docs = [_build_doc(chunk, asset) for chunk, asset in rows if (chunk.text or "").strip()]

    ensure_chunks_collection()
    embedder = get_embedder()

    total = 0
    for i in range(0, len(docs), batch_size):
        batch_docs = docs[i : i + batch_size]
        vectors = embedder.encode([d["text"] for d in batch_docs], is_query=False)

        for doc, vec in zip(batch_docs, vectors):
            doc["vector"] = vec

        total += upsert_chunk_documents(batch_docs)

    return {
        "ok": True,
        "asset_id": asset_id,
        "kb_id": kb_id,
        "chunks_indexed": total,
    }