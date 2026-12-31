"""Persistent Memory statistics, consent controls, and long-term CRUD endpoints."""

from fastapi import APIRouter, Depends, HTTPException

from core.orchestrator.dependencies import get_memory_service
from core.orchestrator.schemas import (
    MemoryConsentUpdateRequest,
    MemoryEntryCreateRequest,
    MemoryEntryUpdateRequest,
)
from core.orchestrator.serializers import serialize_memory_entry
from modules.memory import (
    MemoryConsentError,
    MemoryNotFoundError,
    MemoryService,
    MemoryStorageError,
    MemoryValidationError,
    SecretDetectedError,
)


router = APIRouter(tags=["memory"])


@router.get("/api/v1/memory/stats")
async def get_memory_stats(
    memory_service: MemoryService = Depends(get_memory_service),
):
    try:
        stats = memory_service.get_stats()
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return {
        "sessions_count": stats.sessions_count,
        "messages_count": stats.messages_count,
        "preferences_count": stats.preferences_count,
        "long_term_memories_count": stats.long_term_memories_count,
        "schema_version": stats.schema_version,
    }


@router.get("/api/v1/memory/consent")
async def get_memory_consent(
    memory_service: MemoryService = Depends(get_memory_service),
):
    try:
        consent = memory_service.get_consent_settings()
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return {
        "allow_long_term_memory": consent.allow_long_term_memory,
        "allow_auto_extraction": consent.allow_auto_extraction,
        "require_explicit_confirmation": consent.require_explicit_confirmation,
    }


@router.put("/api/v1/memory/consent")
async def update_memory_consent(
    payload: MemoryConsentUpdateRequest,
    memory_service: MemoryService = Depends(get_memory_service),
):
    try:
        consent = memory_service.update_consent_settings(
            allow_long_term_memory=payload.allow_long_term_memory,
            allow_auto_extraction=payload.allow_auto_extraction,
            require_explicit_confirmation=payload.require_explicit_confirmation,
        )
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return {
        "allow_long_term_memory": consent.allow_long_term_memory,
        "allow_auto_extraction": consent.allow_auto_extraction,
        "require_explicit_confirmation": consent.require_explicit_confirmation,
    }


@router.get("/api/v1/memory/entries")
async def list_or_search_memory_entries(
    q: str | None = None,
    category: str | None = None,
    limit: int = 100,
    memory_service: MemoryService = Depends(get_memory_service),
):
    try:
        if q and q.strip():
            entries = memory_service.search_memories(
                q,
                category=category,
                limit=max(1, min(limit, 200)),
            )
        else:
            entries = memory_service.list_memories(
                category=category,
                limit=max(1, min(limit, 200)),
            )
    except MemoryValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return {
        "entries": [serialize_memory_entry(item) for item in entries],
        "count": len(entries),
    }


@router.post("/api/v1/memory/entries", status_code=201)
async def create_memory_entry(
    payload: MemoryEntryCreateRequest,
    memory_service: MemoryService = Depends(get_memory_service),
):
    try:
        entry = memory_service.add_memory(
            payload.content,
            category=payload.category,
            importance=payload.importance,
            source_session_id=payload.source_session_id,
            tags=payload.tags,
            is_confirmed=True,
        )
    except MemoryConsentError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except (SecretDetectedError, MemoryValidationError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except MemoryNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return serialize_memory_entry(entry)


@router.put("/api/v1/memory/entries/{memory_id}")
async def update_memory_entry(
    memory_id: str,
    payload: MemoryEntryUpdateRequest,
    memory_service: MemoryService = Depends(get_memory_service),
):
    try:
        entry = memory_service.update_memory(
            memory_id,
            content=payload.content,
            category=payload.category,
            importance=payload.importance,
            tags=payload.tags,
        )
    except MemoryNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (SecretDetectedError, MemoryValidationError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return serialize_memory_entry(entry)


@router.delete("/api/v1/memory/entries/{memory_id}")
async def delete_memory_entry(
    memory_id: str,
    memory_service: MemoryService = Depends(get_memory_service),
):
    try:
        deleted = memory_service.delete_memory(memory_id)
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    if not deleted:
        raise HTTPException(status_code=404, detail="Memory entry not found")
    return {"memory_id": memory_id, "status": "deleted"}
