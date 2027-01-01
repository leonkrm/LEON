"""Vision image analysis and visual-context chat endpoints."""

import base64

from fastapi import APIRouter, Depends, HTTPException

from core.config import Settings
from core.conversation.manager import ConversationManager
from core.language import LanguageService, UnsupportedLanguageError
from core.model_router import (
    ModelRouter,
    ModelRouterError,
    ProviderTimeoutError,
)
from core.orchestrator.chat_service import execute_conversation_turn
from core.orchestrator.dependencies import (
    LOCAL_FILE_GUARD,
    get_conversation_manager,
    get_language_service,
    get_model_router,
    get_settings,
    get_vision_service,
)
from core.orchestrator.schemas import VisionAnalyzeRequest, VisionChatRequest
from core.orchestrator.serializers import serialize_vision_result
from core.security import FileAccessDeniedError
from modules.memory import MemoryStorageError
from modules.vision import (
    CameraPermissionError,
    CorruptedImageError,
    ImageTooLargeError,
    UnsupportedImageFormatError,
    VisionError,
    VisionModelError,
    VisionModelUnavailableError,
    VisionResourceLimitError,
    VisionService,
    VisionTimeoutError,
)


router = APIRouter(tags=["vision"])


async def _run_vision_analysis(
    payload: VisionAnalyzeRequest,
    vision_service: VisionService,
    canonical_language: str,
):
    if bool(payload.file_path) == bool(payload.image_base64):
        raise HTTPException(
            status_code=422,
            detail="Provide exactly one of 'file_path' or 'image_base64'",
        )

    try:
        if payload.file_path:
            safe_path = LOCAL_FILE_GUARD.validate_read_path(payload.file_path)
            return await vision_service.analyze_image_file(
                safe_path,
                prompt=payload.prompt,
                language=canonical_language,
                model=payload.model,
            )

        try:
            raw_bytes = base64.b64decode(
                payload.image_base64 or "",
                validate=True,
            )
        except Exception as error:
            raise HTTPException(
                status_code=422,
                detail="image_base64 must be valid base64-encoded image data",
            ) from error

        return await vision_service.analyze_image_bytes(
            raw_bytes,
            filename=payload.filename,
            prompt=payload.prompt,
            language=canonical_language,
            model=payload.model,
        )
    except HTTPException:
        raise
    except FileAccessDeniedError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except CameraPermissionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except ImageTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except UnsupportedImageFormatError as error:
        raise HTTPException(status_code=415, detail=str(error)) from error
    except CorruptedImageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except VisionResourceLimitError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except VisionTimeoutError as error:
        raise HTTPException(status_code=504, detail=str(error)) from error
    except VisionModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (VisionModelError, VisionError) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


@router.get("/api/v1/vision/status")
async def vision_status(
    vision_service: VisionService = Depends(get_vision_service),
):
    return await vision_service.status()


@router.post("/api/v1/vision/analyze")
async def vision_analyze(
    payload: VisionAnalyzeRequest,
    model_router: ModelRouter = Depends(get_model_router),
    language_service: LanguageService = Depends(get_language_service),
    vision_service: VisionService = Depends(get_vision_service),
):
    try:
        canonical_language = language_service.normalize(
            payload.language,
            allow_auto=True,
        )
    except UnsupportedLanguageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    if hasattr(model_router, "prepare_for_external_gpu_workload"):
        await model_router.prepare_for_external_gpu_workload(
            reason="vision_analyze",
            exclude_model=payload.model,
        )

    result = await _run_vision_analysis(
        payload,
        vision_service,
        canonical_language,
    )
    return serialize_vision_result(result)


@router.post("/api/v1/vision/chat")
async def vision_chat(
    payload: VisionChatRequest,
    settings: Settings = Depends(get_settings),
    model_router: ModelRouter = Depends(get_model_router),
    language_service: LanguageService = Depends(get_language_service),
    conversation_manager: ConversationManager = Depends(
        get_conversation_manager
    ),
    vision_service: VisionService = Depends(get_vision_service),
):
    try:
        request_language = language_service.normalize(
            payload.language,
            allow_auto=True,
        )
    except UnsupportedLanguageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    # Validate session before spending vision compute if caller specified one
    if payload.session_id is not None:
        try:
            conversation_manager.get_session(payload.session_id)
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

    if hasattr(model_router, "prepare_for_external_gpu_workload"):
        await model_router.prepare_for_external_gpu_workload(
            reason="vision_chat",
            exclude_model=payload.model,
        )

    vision_result = await _run_vision_analysis(
        payload,
        vision_service,
        request_language,
    )

    combined_user_input = (
        f"{vision_result.conversation_context}\n\n"
        f"User Question: {payload.message.strip()}"
    )

    created_new_session = payload.session_id is None
    try:
        session_id = conversation_manager.get_or_create_session(
            payload.session_id,
            language=request_language,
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

    try:
        outcome = await execute_conversation_turn(
            conversation_manager=conversation_manager,
            language_service=language_service,
            model_router=model_router,
            session_id=session_id,
            user_message=combined_user_input,
            language_probe_text=payload.message,
            request_language=request_language,
            model=payload.chat_model,
            provider=payload.chat_provider,
        )

        return {
            "session_id": outcome.session_id,
            "assistant": settings.app_name,
            "message": outcome.response.content,
            "model": outcome.response.model,
            "provider": outcome.response.provider,
            "language": outcome.resolution.response_language,
            "vision": serialize_vision_result(vision_result),
            "status": "success",
        }
    except ProviderTimeoutError as error:
        if created_new_session:
            conversation_manager.delete_session(session_id)
        raise HTTPException(status_code=504, detail=str(error)) from error
    except ModelRouterError as error:
        if created_new_session:
            conversation_manager.delete_session(session_id)
        raise HTTPException(status_code=502, detail=str(error)) from error
    except MemoryStorageError as error:
        raise HTTPException(
            status_code=503,
            detail="Persistent memory storage is unavailable",
        ) from error
