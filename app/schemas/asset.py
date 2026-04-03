from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict


class AssetRead(BaseModel):
    id: str
    kb_id: str
    original_filename: str
    content_type: Optional[str] = None
    asset_type: str
    source_category: Optional[str] = None
    bucket_name: str
    object_key: str
    size_bytes: int
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)