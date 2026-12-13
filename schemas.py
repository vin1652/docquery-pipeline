
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentCreate(BaseModel):
    document_text: str = Field(
        min_length=1,
        max_length=20_000,
    )


class JobCreate(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=1_000,
    )


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    text: str


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    document_id: int
    question: str
    status: str
    answer: str | None
    error: str | None
    created_at: datetime
    updated_at: datetime
