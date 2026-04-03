from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from app.core.config import settings

MILVUS_ALIAS = "default"


def connect_milvus():
    try:
        connections.connect(
            alias=MILVUS_ALIAS,
            uri=settings.milvus_uri,
            token=settings.milvus_token or None,
        )
    except Exception:
        pass


def ensure_chunks_collection(drop_old: bool = False) -> Collection:
    connect_milvus()

    name = settings.milvus_collection_chunks

    if drop_old and utility.has_collection(name, using=MILVUS_ALIAS):
        utility.drop_collection(name, using=MILVUS_ALIAS)

    if utility.has_collection(name, using=MILVUS_ALIAS):
        collection = Collection(name=name, using=MILVUS_ALIAS)
    else:
        dim = settings.embedding_dim

        fields = [
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, is_primary=True, auto_id=False, max_length=36),
            FieldSchema(name="kb_id", dtype=DataType.VARCHAR, max_length=36),
            FieldSchema(name="asset_id", dtype=DataType.VARCHAR, max_length=36),
            FieldSchema(name="asset_type", dtype=DataType.VARCHAR, max_length=32),
            FieldSchema(name="source_kind", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="source_ref_id", dtype=DataType.VARCHAR, max_length=36),
            FieldSchema(name="page_no", dtype=DataType.INT64),
            FieldSchema(name="start_sec", dtype=DataType.FLOAT),
            FieldSchema(name="end_sec", dtype=DataType.FLOAT),
            FieldSchema(name="bucket_name", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="object_key", dtype=DataType.VARCHAR, max_length=1024),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=8192),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
        ]

        schema = CollectionSchema(fields=fields, description="MM-RAG text chunks collection")
        collection = Collection(name=name, schema=schema, using=MILVUS_ALIAS)

        collection.create_index(
            field_name="vector",
            index_params={
                "index_type": "HNSW",
                "metric_type": "COSINE",
                "params": {"M": 16, "efConstruction": 200},
            },
        )

    collection.load()
    return collection


def upsert_chunk_documents(docs: list[dict]):
    if not docs:
        return 0

    collection = ensure_chunks_collection()

    data = [
        [d["chunk_id"] for d in docs],
        [d["kb_id"] for d in docs],
        [d["asset_id"] for d in docs],
        [d["asset_type"] for d in docs],
        [d["source_kind"] for d in docs],
        [d["source_ref_id"] for d in docs],
        [d["page_no"] for d in docs],
        [d["start_sec"] for d in docs],
        [d["end_sec"] for d in docs],
        [d["bucket_name"] for d in docs],
        [d["object_key"] for d in docs],
        [d["text"] for d in docs],
        [d["vector"] for d in docs],
    ]

    collection.upsert(data)
    collection.flush()
    return len(docs)


def search_chunks(query_vector: list[float], top_k: int, kb_id: str | None = None, asset_id: str | None = None):
    collection = ensure_chunks_collection()

    search_kwargs = dict(
        data=[query_vector],
        anns_field="vector",
        param={"metric_type": "COSINE", "params": {"ef": settings.milvus_search_ef}},
        limit=top_k,
        output_fields=[
            "kb_id",
            "asset_id",
            "asset_type",
            "source_kind",
            "source_ref_id",
            "page_no",
            "start_sec",
            "end_sec",
            "bucket_name",
            "object_key",
            "text",
        ],
    )

    exprs = []
    if kb_id:
        exprs.append(f'kb_id == "{kb_id}"')
    if asset_id:
        exprs.append(f'asset_id == "{asset_id}"')

    if exprs:
        search_kwargs["expr"] = " and ".join(exprs)

    results = collection.search(**search_kwargs)

    hits = []
    for hit in results[0]:
        entity = hit.entity
        hits.append(
            {
                "chunk_id": hit.id,
                "kb_id": entity.get("kb_id"),
                "score": float(hit.score),
                "asset_id": entity.get("asset_id"),
                "asset_type": entity.get("asset_type"),
                "source_kind": entity.get("source_kind"),
                "source_ref_id": entity.get("source_ref_id"),
                "page_no": entity.get("page_no"),
                "start_sec": entity.get("start_sec"),
                "end_sec": entity.get("end_sec"),
                "bucket_name": entity.get("bucket_name"),
                "object_key": entity.get("object_key"),
                "text": entity.get("text"),
            }
        )

    return hits