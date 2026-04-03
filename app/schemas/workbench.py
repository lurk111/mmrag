from typing import Optional

from pydantic import BaseModel, Field


class WorkbenchKBCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    description: Optional[str] = None


class WorkbenchAskRequest(BaseModel):
    kb_id: str
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class WorkbenchConfigResponse(BaseModel):
    active_model_key: str
    active_model_label: str
    active_model_url: str


class WorkbenchKBStatusResponse(BaseModel):
    kb_id: str
    kb_name: str
    is_ready: bool
    asset_count: int
    processed_count: int
    indexed_count: int
    pending_count: int
    not_indexed_count: int
    chunk_count: int
    recent_assets: list[dict]