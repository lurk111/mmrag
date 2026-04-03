from typing import Optional

from pydantic import BaseModel, Field


class RagContextRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    kb_id: Optional[str] = None


class RagAskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    kb_id: Optional[str] = None


class CitationItem(BaseModel):
    rank: int
    chunk_id: str
    kb_id: Optional[str] = None
    asset_id: str
    asset_type: str
    source_kind: str
    source_ref_id: Optional[str] = None
    page_no: Optional[int] = None
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    bucket_name: Optional[str] = None
    object_key: Optional[str] = None
    score: float
    text: str


class RagContextResponse(BaseModel):
    query: str
    kb_id: Optional[str] = None
    top_k: int
    citations: list[CitationItem]
    context: str
    system_prompt: str
    user_prompt: str


class RagAskResponse(BaseModel):
    query: str
    kb_id: Optional[str] = None
    top_k: int
    answer: str
    citations: list[CitationItem]
    context: str
    system_prompt: str
    user_prompt: str
    model_path: Optional[str] = None
    device: Optional[str] = None
    active_model_key: Optional[str] = None
    active_model_label: Optional[str] = None