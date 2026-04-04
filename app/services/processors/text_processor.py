import re
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.asset import Asset
from app.models.chunk import Chunk
from app.services.storage import download_object_to_path
from app.services.text_chunks import chunk_text


def normalize_markdown_text(text: str) -> str:
    text = text or ""

    # 代码块替换
    text = re.sub(r"```.*?```", "\n", text, flags=re.S)

    # 图片语法：![alt](url) -> alt url
    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", r"\1 \2", text)

    # 链接语法：[text](url) -> text url
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 \2", text)

    # 标题符号
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)

    # 列表符号
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.M)
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.M)

    # 表格分隔线
    text = re.sub(r"^\s*\|?[-:\s|]+\|?\s*$", "", text, flags=re.M)

    # HTML 标签简单移除
    text = re.sub(r"<[^>]+>", " ", text)

    # 多空行压缩
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)

    return text.strip()


def process_text(asset: Asset, db: Session) -> dict:
    workdir = Path(settings.app_workdir) / asset.id / "text"
    workdir.mkdir(parents=True, exist_ok=True)

    suffix = Path(asset.original_filename).suffix or ".txt"
    local_file = workdir / f"source{suffix}"
    download_object_to_path(asset.object_key, str(local_file))

    raw_text = local_file.read_text(encoding="utf-8", errors="ignore")

    if suffix.lower() in {".md", ".markdown"}:
        text = normalize_markdown_text(raw_text)
        source_kind = "markdown_doc"
    else:
        text = raw_text.strip()
        source_kind = "text_doc"

    chunks = chunk_text(text)

    created = 0
    for seq_no, piece in enumerate(chunks, start=1):
        row = Chunk(
            asset_id=asset.id,
            source_kind=source_kind,
            source_ref_id=None,
            seq_no=seq_no,
            page_no=None,
            start_sec=None,
            end_sec=None,
            text=piece,
            char_count=len(piece),
            bucket_name=asset.bucket_name,
            object_key=asset.object_key,
        )
        db.add(row)
        created += 1

    db.commit()

    return {
        "chunks_created": created,
    }