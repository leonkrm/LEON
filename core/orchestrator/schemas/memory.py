from pydantic import BaseModel, Field


class MemoryConsentUpdateRequest(BaseModel):
    allow_long_term_memory: bool | None = None
    allow_auto_extraction: bool | None = None
    require_explicit_confirmation: bool | None = None


class MemoryEntryCreateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    category: str = Field(default="note", min_length=1, max_length=32)
    importance: int = Field(default=3, ge=1, le=5)
    tags: list[str] = Field(default_factory=list)
    source_session_id: str | None = None


class MemoryEntryUpdateRequest(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=4000)
    category: str | None = Field(default=None, min_length=1, max_length=32)
    importance: int | None = Field(default=None, ge=1, le=5)
    tags: list[str] | None = None
