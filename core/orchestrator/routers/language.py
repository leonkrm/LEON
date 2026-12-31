"""Multilingual configuration and global user language preference endpoints."""

from fastapi import APIRouter, Depends, HTTPException

from core.conversation.manager import DEFAULT_LANGUAGE
from core.language import LanguageService, UnsupportedLanguageError
from core.orchestrator.dependencies import get_language_service
from core.orchestrator.schemas import (
    LanguagePreferenceRequest,
    UserLanguagePreferenceResponse,
)
from modules.memory import MemoryStorageError


router = APIRouter(tags=["language"])


@router.get("/api/v1/languages")
async def list_languages(
    language_service: LanguageService = Depends(get_language_service),
):
    return {
        "default_mode": DEFAULT_LANGUAGE,
        "user_preferred_language": language_service.get_user_language(),
        "supported": [
            {
                "code": item.code,
                "name": item.name,
                "native_name": item.native_name,
                "status": item.status,
            }
            for item in language_service.registry.list_languages(
                include_planned=False
            )
        ],
        "planned": [
            {
                "code": item.code,
                "name": item.name,
                "native_name": item.native_name,
                "status": item.status,
            }
            for item in language_service.registry.list_languages(
                include_planned=True
            )
            if not item.enabled
        ],
    }


@router.get(
    "/api/v1/preferences/language",
    response_model=UserLanguagePreferenceResponse,
)
async def get_user_language_preference(
    language_service: LanguageService = Depends(get_language_service),
):
    try:
        preferred = language_service.get_user_language()
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return UserLanguagePreferenceResponse(
        language=preferred,
        locked=preferred != DEFAULT_LANGUAGE,
    )


@router.put(
    "/api/v1/preferences/language",
    response_model=UserLanguagePreferenceResponse,
)
async def set_user_language_preference(
    payload: LanguagePreferenceRequest,
    language_service: LanguageService = Depends(get_language_service),
):
    try:
        preferred = language_service.set_user_language(payload.language)
    except UnsupportedLanguageError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error

    return UserLanguagePreferenceResponse(
        language=preferred,
        locked=preferred != DEFAULT_LANGUAGE,
    )
