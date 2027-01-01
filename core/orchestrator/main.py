"""LEON Core FastAPI application assembly and backward-compatible exports.

Run with:
    uvicorn core.orchestrator.main:app --host 127.0.0.1 --port 8000
"""

from fastapi import FastAPI

from core.orchestrator.dependencies import (
    LOCAL_FILE_GUARD as _LOCAL_FILE_GUARD,
    get_agent_orchestrator,
    get_backup_manager,
    get_conversation_manager,
    get_integration_manager,
    get_knowledge_service,
    get_language_service,
    get_memory_service,
    get_model_router,
    get_settings,
    get_vision_service,
    get_voice_session_manager,
    is_privileged_status_caller as _is_privileged_status_caller,
)
from core.orchestrator.lifespan import (
    APP_VERSION,
    ensure_state as _ensure_state,
    lifespan,
)
from core.orchestrator.routers import ALL_ROUTERS
from core.orchestrator.schemas import (
    ActiveModelRequest,
    AgentDisableRequest,
    AgentStepInput,
    AgentTaskCreateRequest,
    ApprovalDecisionRequest,
    BackupCreateRequest,
    ChatRequest,
    ChatResponse,
    IntegrationExecuteRequest,
    KnowledgeAskRequest,
    KnowledgeIngestRequest,
    KnowledgeSearchRequest,
    LanguagePreferenceRequest,
    MemoryConsentUpdateRequest,
    MemoryEntryCreateRequest,
    MemoryEntryUpdateRequest,
    ModelUnloadRequest,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionDeleteResponse,
    SessionLanguageResponse,
    SpeechSynthesizeRequest,
    UserLanguagePreferenceResponse,
    VisionAnalyzeRequest,
    VisionChatRequest,
    VoiceListenRequest,
    VoiceSessionCreateRequest,
    VoiceTurnAudioRequest,
)
from core.security import (
    APIAccessControlMiddleware,
    RequestSizeLimitMiddleware,
    install_secret_redaction,
)


install_secret_redaction()


def create_app() -> FastAPI:
    """Create and configure the LEON Core FastAPI application."""
    application = FastAPI(
        title="LEON Core",
        description="Personal AI Companion and Agent System",
        version=APP_VERSION,
        lifespan=lifespan,
    )
    # RequestSizeLimit runs inside APIAccessControl so unauthorized LAN calls are rejected first
    application.add_middleware(RequestSizeLimitMiddleware)
    application.add_middleware(APIAccessControlMiddleware)

    for router in ALL_ROUTERS:
        application.include_router(router)

    return application


app = create_app()


__all__ = [
    "APP_VERSION",
    "ActiveModelRequest",
    "AgentDisableRequest",
    "AgentStepInput",
    "AgentTaskCreateRequest",
    "ApprovalDecisionRequest",
    "BackupCreateRequest",
    "ChatRequest",
    "ChatResponse",
    "IntegrationExecuteRequest",
    "KnowledgeAskRequest",
    "KnowledgeIngestRequest",
    "KnowledgeSearchRequest",
    "LanguagePreferenceRequest",
    "MemoryConsentUpdateRequest",
    "MemoryEntryCreateRequest",
    "MemoryEntryUpdateRequest",
    "ModelUnloadRequest",
    "SessionCreateRequest",
    "SessionCreateResponse",
    "SessionDeleteResponse",
    "SessionLanguageResponse",
    "SpeechSynthesizeRequest",
    "UserLanguagePreferenceResponse",
    "VisionAnalyzeRequest",
    "VisionChatRequest",
    "VoiceListenRequest",
    "VoiceSessionCreateRequest",
    "VoiceTurnAudioRequest",
    "_LOCAL_FILE_GUARD",
    "_ensure_state",
    "_is_privileged_status_caller",
    "app",
    "create_app",
    "get_agent_orchestrator",
    "get_backup_manager",
    "get_conversation_manager",
    "get_integration_manager",
    "get_knowledge_service",
    "get_language_service",
    "get_memory_service",
    "get_model_router",
    "get_settings",
    "get_vision_service",
    "get_voice_session_manager",
    "lifespan",
]
