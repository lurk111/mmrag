from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "dev"
    api_title: str = "MM-RAG API"
    api_version: str = "0.1.0"

    postgres_dsn: str
    redis_url: str

    milvus_uri: str
    milvus_token: str = ""

    s3_endpoint: str
    s3_access_key: str
    s3_secret_key: str
    s3_bucket: str
    s3_region: str = "us-east-1"

    app_workdir: str = "/root/autodl-tmp/mmrag/workdir"
    text_chunk_size: int = 500
    text_chunk_overlap: int = 100

    asr_model_size: str = "small"
    asr_device: str = "cuda"
    asr_language: str = ""

    embedding_model_name: str = "BAAI/bge-m3"
    embedding_model_path: str = ""
    embedding_device: str = "cuda"
    embedding_max_length: int = 512
    embedding_dim: int = 1024

    milvus_collection_chunks: str = "kb_chunks"
    retrieval_top_k: int = 5
    milvus_search_ef: int = 64

    hybrid_dense_candidate_k: int = 12
    hybrid_lexical_candidate_k: int = 12
    retrieval_rrf_k: int = 60

    qwen_infer_url: str = "http://127.0.0.1:6009/generate"
    qwen_max_new_tokens: int = 256
    qwen_temperature: float = 0.1
    qwen_top_p: float = 0.9
    rag_ask_top_k: int = 5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()