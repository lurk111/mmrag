import mimetypes
import re
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import uuid4

import boto3
from botocore.client import Config

from app.core.config import settings


def get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key,
        region_name=settings.s3_region,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def normalize_segment(value: Optional[str], default: str = "uploads") -> str:
    if not value:
        return default
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_\-]+", "_", value)
    return value or default


def guess_asset_type(filename: str, content_type: Optional[str]) -> str:
    suffix = Path(filename or "").suffix.lower()
    ct = (content_type or "").lower()

    if ct == "application/pdf" or suffix == ".pdf":
        return "pdf"

    if ct.startswith("image/") or suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        return "image"

    if ct.startswith("video/") or suffix in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        return "video"

    if ct.startswith("audio/") or suffix in {".mp3", ".wav", ".m4a", ".aac", ".flac"}:
        return "audio"

    # 新增：文本类文档
    if ct in {"text/plain", "text/markdown", "text/x-markdown"} or suffix in {".txt", ".md", ".markdown"}:
        return "text"

    return "other"


def build_object_key(asset_type: str, original_filename: str, source_category: Optional[str] = None) -> str:
    suffix = Path(original_filename or "").suffix.lower()
    safe_source = normalize_segment(source_category, default="uploads")
    now = datetime.utcnow()
    uid = uuid4().hex
    return f"raw/{safe_source}/{asset_type}/{now:%Y/%m/%d}/{uid}{suffix}"


def upload_bytes(
    file_bytes: bytes,
    object_key: str,
    content_type: Optional[str] = None,
) -> None:
    s3 = get_s3_client()

    kwargs = {
        "Bucket": settings.s3_bucket,
        "Key": object_key,
        "Body": file_bytes,
    }
    if content_type:
        kwargs["ContentType"] = content_type

    s3.put_object(**kwargs)


def upload_file(
    local_path: str,
    object_key: str,
    content_type: Optional[str] = None,
) -> None:
    path = Path(local_path)
    if not path.exists():
        raise FileNotFoundError(f"Local file not found: {local_path}")

    body = path.read_bytes()
    if content_type is None:
        guessed, _ = mimetypes.guess_type(str(path))
        content_type = guessed

    upload_bytes(body, object_key, content_type=content_type)


def download_object_to_path(object_key: str, local_path: str) -> None:
    s3 = get_s3_client()
    path = Path(local_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(settings.s3_bucket, object_key, str(path))


def generate_presigned_get_url(
    object_key: str,
    bucket_name: Optional[str] = None,
    expires_in: int = 3600,
) -> str:
    s3 = get_s3_client()
    bucket = bucket_name or settings.s3_bucket

    return s3.generate_presigned_url(
        "get_object",
        Params={
            "Bucket": bucket,
            "Key": object_key,
        },
        ExpiresIn=expires_in,
    )