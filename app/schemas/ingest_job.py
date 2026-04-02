from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict


class IngestJobRead(BaseModel):
    id: str
    asset_id: str
    job_type: str
    status: str
    error_message: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)