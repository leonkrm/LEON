from pydantic import BaseModel, Field, field_validator

from core.conversation.manager import DEFAULT_LANGUAGE


class KnowledgeIngestRequest(BaseModel):
    file_path: str = Field(min_length=1, max_length=4096)
    reindex: bool = False

    @field_validator("file_path")
    @classmethod
    def validate_file_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("file_path cannot be empty")
        return cleaned


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_ids: list[str] | None = None
    min_score: float = Field(default=0.12, ge=0.0, le=1.0)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query cannot be empty or whitespace")
        return value


class KnowledgeAskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_ids: list[str] | None = None
    min_score: float = Field(default=0.12, ge=0.0, le=1.0)
    language: str = Field(default=DEFAULT_LANGUAGE, min_length=1, max_length=32)
    model: str | None = Field(default=None, min_length=1, max_length=128)
    provider: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query cannot be empty or whitespace")
        return value
