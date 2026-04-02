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

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()