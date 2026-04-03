from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import BigInteger, DateTime, ForeignKey, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class Asset(Base):
    __tablename__ = "assets"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )

    kb_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="SET NULL"),
        nullable=False,
        index=True,
    )

    original_filename: Mapped[str] = mapped_column(String(512), nullable=False)
    content_type: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    asset_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    source_category: Mapped[Optional[str]] = mapped_column(String(50), nullable=True, index=True)

    bucket_name: Mapped[str] = mapped_column(String(255), nullable=False)
    object_key: Mapped[str] = mapped_column(String(1024), nullable=False, unique=True)

    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)

    # uploaded / pending_ingest / processing / processed / failed
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="uploaded", index=True)

    # not_indexed / indexed / index_failed
    index_status: Mapped[str] = mapped_column(String(50), nullable=False, default="not_indexed", index=True)

    last_indexed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    parse_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    kb: Mapped["KnowledgeBase"] = relationship(back_populates="assets")

    ingest_jobs: Mapped[list["IngestJob"]] = relationship(
        back_populates="asset",
        cascade="all, delete-orphan",
    )

    pages: Mapped[list["AssetPage"]] = relationship(
        back_populates="asset",
        cascade="all, delete-orphan",
    )

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="asset",
        cascade="all, delete-orphan",
    )

    segments: Mapped[list["AssetSegment"]] = relationship(
        back_populates="asset",
        cascade="all, delete-orphan",
    )