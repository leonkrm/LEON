"""Conversation session lifecycle and chat endpoints."""

import logging

from fastapi import APIRouter, Body, Depends, HTTPException

from core.config import Settings
from core.conversation.manager import ConversationManager, DEFAULT_LANGUAGE
from core.language import LanguageService, UnsupportedLanguageError
from core.model_router import (
    ModelRouter,
    ModelRouterError,
    ProviderDisabledError,
    ProviderNotFoundError,
    ProviderTimeoutError,
    ResourceBudgetError,
)
from core.orchestrator.chat_service import execute_conversation_turn
from core.orchestrator.dependencies import (
    get_conversation_manager,
    get_language_service,
    get_model_router,
    get_settings,
)
from core.orchestrator.schemas import (
    ChatRequest,
    ChatResponse,
    LanguagePreferenceRequest,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionDeleteResponse,
    SessionLanguageResponse,
)
from modules.memory import MemoryStorageError


logger = logging.getLogger(__name__)
router = APIRouter(tags=["conversation"])


@router.post(
    "/api/v1/sessions",
    response_model=SessionCreateResponse,
    status_code=201,
)
async def create_session(
    payload: SessionCreateRequest | None = Body(default=None),
    language_service: LanguageService = Depends(get_language_service),
    conversation_manager: ConversationManager = Depends(
        get_conversation_manager
    ),
):
    raw_language = payload.language if payload is not None else DEFAULT_LANGUAGE
    try:
        canonical_language = language_service.normalize(
            raw_language,
            allow_auto=True,
        )
    except UnsupportedLanguageError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    try:
        session_id = conversation_manager.create_session(
            language=canonical_language
        )
    except MemoryStorageError as error:
        logger.error(
            "Persistent memory storage error on create_session: %s",
            error,
        )
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return SessionCreateResponse(
        session_id=session_id,
        language=canonical_language,
        status="created",
    )


@router.get("/api/v1/sessions")
async def list_sessions(
    conversation_manager: ConversationManager = Depends(
        get_conversation_manager
    ),
):
    try:
        if conversation_manager.memory_service is not None:
            records = conversation_manager.memory_service.list_sessions(limit=200)
            sessions_out = [
                {
                    "session_id": rec.session_id,
                    "language": rec.language,
                    "title": rec.title,
                    "created_at": rec.created_at.isoformat(),
                    "updated_at": rec.updated_at.isoformat(),
                }
                for rec in records
            ]
        else:
            sessions_out = [
                {
                    "session_id": conv.session_id,
                    "language": conv.language,
                    "title": None,
                    "created_at": None,
                    "updated_at": None,
                }
                for conv in reversed(list(conversation_manager.sessions.values()))
            ]
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return {"sessions": sessions_out, "count": len(sessions_out)}


@router.get("/api/v1/sessions/{session_id}/messages")
async def get_session_messages(
    session_id: str,
    conversation_manager: ConversationManager = Depends(
        get_conversation_manager
    ),
):
    try:
        session = conversation_manager.get_session(session_id)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Conversation session not found",
        ) from error
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return {
        "session_id": session.session_id,
        "language": session.language,
        "messages": [dict(msg) for msg in session.messages],
        "count": len(session.messages),
    }


@router.get(
    "/api/v1/sessions/{session_id}/language",
    response_model=SessionLanguageResponse,
)
async def get_session_language(
    session_id: str,
    conversation_manager: ConversationManager = Depends(
        get_conversation_manager
    ),
):
    try:
        session = conversation_manager.get_session(session_id)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Conversation session not found",
        ) from error
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return SessionLanguageResponse(
        session_id=session_id,
        language=session.language,
        last_detected_language=session.last_detected_language,
        locked=session.language != DEFAULT_LANGUAGE,
    )


@router.put(
    "/api/v1/sessions/{session_id}/language",
    response_model=SessionLanguageResponse,
)
async def set_session_language(
    session_id: str,
    payload: LanguagePreferenceRequest,
    language_service: LanguageService = Depends(get_language_service),
    conversation_manager: ConversationManager = Depends(
        get_conversation_manager
    ),
):
    try:
        canonical = language_service.normalize(
            payload.language,
            allow_auto=True,
        )
    except UnsupportedLanguageError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    try:
        updated = conversation_manager.set_session_language(
            session_id,
            canonical,
        )
        last_detected = conversation_manager.get_last_detected_language(
            session_id
        )
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Conversation session not found",
        ) from error
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return SessionLanguageResponse(
        session_id=session_id,
        language=updated,
        last_detected_language=last_detected,
        locked=updated != DEFAULT_LANGUAGE,
    )


@router.post("/api/v1/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    settings: Settings = Depends(get_settings),
    model_router: ModelRouter = Depends(get_model_router),
    language_service: LanguageService = Depends(get_language_service),
    conversation_manager: ConversationManager = Depends(
        get_conversation_manager
    ),
):
    try:
        request_language = language_service.normalize(
            request.language,
            allow_auto=True,
        )
    except UnsupportedLanguageError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    created_new_session = request.session_id is None

    try:
        session_id = conversation_manager.get_or_create_session(
            request.session_id,
            language=request_language,
        )
    except KeyError as error:
        logger.warning(
            "Chat requested unknown session_id=%s",
            request.session_id,
        )
        raise HTTPException(
            status_code=404,
            detail="Conversation session not found",
        ) from error
    except MemoryStorageError as error:
        logger.error("Persistent memory storage error on chat init: %s", error)
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    try:
        outcome = await execute_conversation_turn(
            conversation_manager=conversation_manager,
            language_service=language_service,
            model_router=model_router,
            session_id=session_id,
            user_message=request.message,
            request_language=request_language,
            model=request.model,
            provider=request.provider,
        )
        return ChatResponse(
            session_id=outcome.session_id,
            assistant=settings.app_name,
            message=outcome.response.content,
            model=outcome.response.model,
            provider=outcome.response.provider,
            status="success",
            language=outcome.resolution.response_language,
            detected_language=outcome.resolution.detected_language,
            language_source=outcome.resolution.source,
        )

    except KeyError as error:
        logger.warning(
            "Session removed during chat request: session_id=%s",
            session_id,
        )
        raise HTTPException(
            status_code=404,
            detail="Conversation session not found",
        ) from error

    except MemoryStorageError as error:
        logger.error("Persistent memory storage error during chat: %s", error)
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    except (ProviderNotFoundError, ProviderDisabledError) as error:
        if created_new_session:
            conversation_manager.delete_session(session_id)
        logger.warning("Invalid model provider requested: %s", error)
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except ProviderTimeoutError as error:
        if created_new_session:
            conversation_manager.delete_session(session_id)
        logger.error("Model request timed out: %s", error)
        raise HTTPException(
            status_code=504,
            detail=str(error),
        ) from error

    except ResourceBudgetError as error:
        if created_new_session:
            conversation_manager.delete_session(session_id)
        logger.warning("Insufficient hardware resources for model route: %s", error)
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error

    except ModelRouterError as error:
        if created_new_session:
            conversation_manager.delete_session(session_id)
        logger.error("Model request failed: %s", error)
        raise HTTPException(
            status_code=502,
            detail=str(error),
        ) from error

    except ValueError as error:
        if created_new_session:
            conversation_manager.delete_session(session_id)
        logger.warning("Invalid chat request: %s", error)
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        if created_new_session:
            conversation_manager.delete_session(session_id)
        logger.exception("Unexpected error while handling /api/v1/chat")
        raise HTTPException(
            status_code=500,
            detail="Internal server error",
        ) from error


@router.delete(
    "/api/v1/sessions/{session_id}",
    response_model=SessionDeleteResponse,
)
async def delete_session(
    session_id: str,
    conversation_manager: ConversationManager = Depends(
        get_conversation_manager
    ),
):
    try:
        deleted = conversation_manager.delete_session(session_id)
    except MemoryStorageError as error:
        logger.error(
            "Persistent memory storage error on delete_session: %s",
            error,
        )
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Conversation session not found",
        )

    return SessionDeleteResponse(
        session_id=session_id,
        status="deleted",
    )
