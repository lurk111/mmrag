from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class KnowledgeBaseCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    description: Optional[str] = None


class KnowledgeBaseRead(BaseModel):
    id: str
    name: str
    description: Optional[str] = None
    is_default: bool
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)