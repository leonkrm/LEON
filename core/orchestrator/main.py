import base64
from contextlib import asynccontextmanager
import inspect
import logging

from fastapi import Body, Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from core.config import Settings, load_settings
from core.conversation.manager import ConversationManager, DEFAULT_LANGUAGE
from core.language import (
    LanguageService,
    UnsupportedLanguageError,
    load_language_registry,
)
from core.model_router import (
    ModelRouter,
    ModelRouterError,
    ProviderDisabledError,
    ProviderNotFoundError,
    ProviderTimeoutError,
    load_router_config,
)
from core.reliability import (
    BackupError,
    BackupIntegrityError,
    BackupNotFoundError,
    DatabaseBackupManager,
    check_database_integrity,
)
from core.security.middleware import (
    extract_token_from_mapping,
    is_token_authorized,
)
from core.security import (
    APIAccessControlMiddleware,
    FileAccessDeniedError,
    RequestSizeLimitMiddleware,
    SafeLocalFileGuard,
    install_secret_redaction,
)
from modules.agent import (
    AgentDisabledError,
    AgentOrchestrator,
    ForbiddenActionError,
    PlanValidationError,
    TaskNotFoundError,
    build_default_agent_orchestrator,
)
from modules.integrations import (
    IntegrationConfigError,
    IntegrationManager,
    IntegrationNotFoundError,
    IntegrationPermissionError,
    IntegrationRequest,
    IntegrationResourceError,
    IntegrationResponseError,
    IntegrationTimeoutError,
    IntegrationUnavailableError,
    build_default_integration_manager,
)
from modules.knowledge import (
    CorruptedDocumentError,
    DocumentNotFoundError,
    DuplicateDocumentError,
    EmbeddingError,
    EmptyDocumentError,
    FileTooLargeError,
    KnowledgeService,
    KnowledgeStorageError,
    RAGPipeline,
    SQLiteVectorStore,
    UnsupportedFileTypeError,
)
from modules.memory import (
    MemoryConsentError,
    MemoryNotFoundError,
    MemoryService,
    MemoryStorageError,
    MemoryValidationError,
    SQLiteMemoryRepository,
    SecretDetectedError,
)
from modules.speech import (
    AudioClip,
    AudioDeviceError,
    AudioQualityError,
    CoreReply,
    EspeakNGTTSEngine,
    FasterWhisperSTTEngine,
    HybridTTSEngine,
    MicrophoneNotFoundError,
    PipeWireAudioInput,
    PipeWireAudioOutput,
    PiperTTSEngine,
    STTError,
    SpeechError,
    SpeechLanguageBridge,
    SpeechMemoryGuard,
    TTSError,
    VoiceSessionManager,
    VoiceSessionNotFoundError,
)
from modules.vision import (
    CameraPermissionError,
    CorruptedImageError,
    ImageResourceLimits,
    ImageTooLargeError,
    OllamaVisionProvider,
    UnsupportedImageFormatError,
    VisionError,
    VisionModelError,
    VisionModelUnavailableError,
    VisionResourceLimitError,
    VisionService,
    VisionTimeoutError,
)


logger = logging.getLogger(__name__)
install_secret_redaction()

APP_VERSION = "1.0.0"
_LOCAL_FILE_GUARD = SafeLocalFileGuard()


def _ensure_state(app_instance: FastAPI) -> None:
    if not hasattr(app_instance.state, "settings"):
        app_instance.state.settings = load_settings()

    settings: Settings = app_instance.state.settings

    if not hasattr(app_instance.state, "model_router"):
        router_config = load_router_config(
            config_path=settings.resolved_models_config_path,
            settings=settings,
        )
        app_instance.state.model_router = ModelRouter(config=router_config)

    if not hasattr(app_instance.state, "memory_service"):
        repository = SQLiteMemoryRepository(settings.resolved_memory_db_path)
        memory_service = MemoryService(
            repository,
            max_context_messages=settings.max_conversation_messages,
            max_context_chars=settings.max_context_chars,
        )
        memory_service.initialize()
        app_instance.state.memory_service = memory_service

    if not hasattr(app_instance.state, "language_service"):
        registry = load_language_registry(
            config_path=settings.resolved_languages_config_path,
        )
        app_instance.state.language_service = LanguageService(
            registry=registry,
            memory_service=app_instance.state.memory_service,
        )

    if not hasattr(app_instance.state, "conversation_manager"):
        app_instance.state.conversation_manager = ConversationManager(
            max_messages=settings.max_conversation_messages,
            max_sessions=settings.max_sessions,
            max_context_chars=settings.max_context_chars,
            memory_service=app_instance.state.memory_service,
        )

    if not hasattr(app_instance.state, "knowledge_service"):
        vector_store = SQLiteVectorStore(settings.resolved_knowledge_db_path)
        knowledge_service = KnowledgeService(
            vector_store=vector_store,
            max_file_size_bytes=settings.knowledge_max_file_mb * 1024 * 1024,
        )
        knowledge_service.initialize()
        app_instance.state.knowledge_service = knowledge_service

    if not hasattr(app_instance.state, "agent_orchestrator"):
        app_instance.state.agent_orchestrator = build_default_agent_orchestrator(
            settings.resolved_agent_workspace_path,
            knowledge_service=app_instance.state.knowledge_service,
            model_router=app_instance.state.model_router,
            memory_service=app_instance.state.memory_service,
        )

    if not hasattr(app_instance.state, "voice_session_manager"):
        async def _voice_core_responder(
            text: str,
            chat_session_id: str | None,
            response_language: str,
            language_instruction: str | None,
        ) -> CoreReply:
            cm: ConversationManager = app_instance.state.conversation_manager
            mr: ModelRouter = app_instance.state.model_router
            sid = cm.get_or_create_session(chat_session_id)
            lock = cm.get_session_lock(sid)
            async with lock:
                messages = cm.build_messages(sid, user_message=text)
                gen_kwargs: dict[str, object] = {}
                if _accepts_kwarg(mr.generate, "language_instruction"):
                    gen_kwargs["language_instruction"] = language_instruction
                res = await mr.generate(messages, **gen_kwargs)
                cm.add_message(sid, role="user", content=text)
                cm.add_message(sid, role="assistant", content=res.content)
            return CoreReply(
                text=res.content,
                chat_session_id=sid,
                language=response_language,
            )

        app_instance.state.voice_session_manager = VoiceSessionManager(
            audio_input=PipeWireAudioInput(),
            stt_engine=FasterWhisperSTTEngine(),
            tts_engine=HybridTTSEngine(
                primary=PiperTTSEngine(),
                fallback=EspeakNGTTSEngine(),
            ),
            audio_output=PipeWireAudioOutput(),
            core_responder=_voice_core_responder,
            language_bridge=SpeechLanguageBridge(
                app_instance.state.language_service
            ),
        )

    if not hasattr(app_instance.state, "vision_service"):
        vision_limits = ImageResourceLimits(
            max_file_size_bytes=settings.vision_max_image_mb * 1024 * 1024,
        )
        app_instance.state.vision_service = VisionService(
            provider=OllamaVisionProvider(
                base_url=settings.ollama_base_url,
                default_model=settings.vision_model,
                timeout=vision_limits.max_inference_timeout_seconds,
            ),
            limits=vision_limits,
        )

    if not hasattr(app_instance.state, "integration_manager"):
        app_instance.state.integration_manager = (
            build_default_integration_manager()
        )

    if not hasattr(app_instance.state, "backup_manager"):
        app_instance.state.backup_manager = DatabaseBackupManager(
            settings.resolved_backup_dir_path
        )


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    state_keys = (
        "settings",
        "model_router",
        "memory_service",
        "language_service",
        "conversation_manager",
        "knowledge_service",
        "agent_orchestrator",
        "voice_session_manager",
        "vision_service",
        "integration_manager",
        "backup_manager",
    )
    preexisting = {
        key for key in state_keys if hasattr(app_instance.state, key)
    }
    try:
        _ensure_state(app_instance)
        active_route = app_instance.state.model_router.get_active_route()
        logger.info(
            "Starting %s (%s) with route=%s/%s memory_db=%s knowledge_db=%s",
            app_instance.state.settings.app_name,
            app_instance.state.settings.env,
            active_route.provider,
            active_route.model,
            app_instance.state.settings.resolved_memory_db_path,
            app_instance.state.settings.resolved_knowledge_db_path,
        )
        yield
    finally:
        if "model_router" not in preexisting:
            router: ModelRouter | None = getattr(
                app_instance.state,
                "model_router",
                None,
            )
            if router is not None:
                await router.aclose()

        if "memory_service" not in preexisting:
            memory_service: MemoryService | None = getattr(
                app_instance.state,
                "memory_service",
                None,
            )
            if memory_service is not None:
                memory_service.close()

        if "knowledge_service" not in preexisting:
            knowledge_service: KnowledgeService | None = getattr(
                app_instance.state,
                "knowledge_service",
                None,
            )
            if knowledge_service is not None:
                knowledge_service.close()

        if "voice_session_manager" not in preexisting:
            voice_manager: VoiceSessionManager | None = getattr(
                app_instance.state,
                "voice_session_manager",
                None,
            )
            if voice_manager is not None:
                await voice_manager.audio_output.stop()

        if "vision_service" not in preexisting:
            vision_service: VisionService | None = getattr(
                app_instance.state,
                "vision_service",
                None,
            )
            if vision_service is not None:
                await vision_service.aclose()

        if "integration_manager" not in preexisting:
            integration_manager: IntegrationManager | None = getattr(
                app_instance.state,
                "integration_manager",
                None,
            )
            if integration_manager is not None:
                await integration_manager.aclose()

        for key in state_keys:
            if key not in preexisting and hasattr(app_instance.state, key):
                delattr(app_instance.state, key)


app = FastAPI(
    title="LEON Core",
    description="Personal AI Companion and Agent System",
    version=APP_VERSION,
    lifespan=lifespan,
)
# RequestSizeLimit runs inside APIAccessControl so unauthorized LAN calls are rejected first
app.add_middleware(RequestSizeLimitMiddleware)
app.add_middleware(APIAccessControlMiddleware)


def get_settings(request: Request) -> Settings:
    _ensure_state(request.app)
    return request.app.state.settings


def get_model_router(request: Request) -> ModelRouter:
    _ensure_state(request.app)
    return request.app.state.model_router


def get_memory_service(request: Request) -> MemoryService:
    _ensure_state(request.app)
    return request.app.state.memory_service


def get_language_service(request: Request) -> LanguageService:
    _ensure_state(request.app)
    return request.app.state.language_service


def get_conversation_manager(request: Request) -> ConversationManager:
    _ensure_state(request.app)
    return request.app.state.conversation_manager


def get_knowledge_service(request: Request) -> KnowledgeService:
    _ensure_state(request.app)
    return request.app.state.knowledge_service


def get_agent_orchestrator(request: Request) -> AgentOrchestrator:
    _ensure_state(request.app)
    return request.app.state.agent_orchestrator


def get_voice_session_manager(request: Request) -> VoiceSessionManager:
    _ensure_state(request.app)
    return request.app.state.voice_session_manager


def get_vision_service(request: Request) -> VisionService:
    _ensure_state(request.app)
    return request.app.state.vision_service


def get_integration_manager(request: Request) -> IntegrationManager:
    _ensure_state(request.app)
    return request.app.state.integration_manager


def get_backup_manager(request: Request) -> DatabaseBackupManager:
    _ensure_state(request.app)
    return request.app.state.backup_manager


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description=(
            "Existing conversation session ID. Omit or pass null to create "
            "a new session; unknown IDs return HTTP 404."
        ),
    )
    language: str = Field(
        default=DEFAULT_LANGUAGE,
        min_length=1,
        max_length=32,
        description=(
            "Response language ('auto', 'ru', 'kk', 'en', 'ko', 'zh' or "
            "supported aliases). Explicit non-'auto' values pin the session "
            "language; 'auto' respects existing session/user preferences "
            "or auto-detects the message language."
        ),
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description=(
            "Optional model override (e.g. 'qwen3:8b' or 'provider/model'). "
            "Uses active router default when omitted."
        ),
    )
    provider: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description=(
            "Optional provider override. Uses active router default when omitted."
        ),
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be empty or whitespace")
        return value

    @field_validator("session_id", "model", "provider")
    @classmethod
    def validate_optional_identifier(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier cannot be empty or whitespace")
        return cleaned

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Language cannot be empty")
        return cleaned


class ChatResponse(BaseModel):
    session_id: str
    assistant: str
    message: str
    model: str
    provider: str
    status: str
    language: str = DEFAULT_LANGUAGE
    detected_language: str | None = None
    language_source: str = "detected"


class SessionCreateRequest(BaseModel):
    language: str = Field(default=DEFAULT_LANGUAGE, min_length=1, max_length=32)

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Language cannot be empty")
        return cleaned


class SessionCreateResponse(BaseModel):
    session_id: str
    language: str = DEFAULT_LANGUAGE
    status: str


class SessionDeleteResponse(BaseModel):
    session_id: str
    status: str


class LanguagePreferenceRequest(BaseModel):
    language: str = Field(min_length=1, max_length=32)

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Language cannot be empty")
        return cleaned


class SessionLanguageResponse(BaseModel):
    session_id: str
    language: str
    last_detected_language: str | None = None
    locked: bool


class UserLanguagePreferenceResponse(BaseModel):
    language: str
    locked: bool


def _accepts_kwarg(func: object, kwarg: str) -> bool:
    try:
        sig = inspect.signature(func)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    )


def _is_privileged_status_caller(
    request: Request,
    settings: Settings,
) -> bool:
    """Return True when caller may view detailed Core diagnostics.

    When LEON_API_TOKEN is configured (or LAN access is enabled), detailed
    metadata requires a valid Bearer / X-LEON-API-Key token. Local loopback
    without a configured token remains backward-compatible.
    """
    if not settings.api_auth_token and not settings.allow_lan_access:
        return True
    provided = extract_token_from_mapping(request.headers)
    return is_token_authorized(provided, settings.api_auth_token)


@app.get("/")
async def root(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    if not _is_privileged_status_caller(request, settings):
        return {
            "name": settings.app_name,
            "status": "running",
        }
    return {
        "name": settings.app_name,
        "env": settings.env,
        "version": APP_VERSION,
        "status": "running",
    }


@app.get("/health")
async def health(
    request: Request,
    settings: Settings = Depends(get_settings),
    model_router: ModelRouter = Depends(get_model_router),
    memory_service: MemoryService = Depends(get_memory_service),
):
    if not _is_privileged_status_caller(request, settings):
        return {
            "leon_core": "running",
            "status": "ok",
        }

    memory_available = memory_service.health_check()

    if hasattr(model_router, "check_health"):
        router_health = await model_router.check_health()
        return {
            "leon_core": "running",
            "provider": router_health.default_provider,
            "provider_status": (
                "connected" if router_health.available else "unavailable"
            ),
            "model": router_health.default_model,
            "model_available": router_health.model_available,
            "providers": {
                name: {
                    "status": "connected" if info.available else "unavailable",
                    "model": info.default_model,
                    "model_available": info.model_available,
                    "is_local": info.is_local,
                    "enabled": info.enabled,
                }
                for name, info in router_health.providers.items()
            },
            "memory": "connected" if memory_available else "unavailable",
        }

    provider_available = await model_router.health()
    model_ready = (
        await model_router.model_available() if provider_available else False
    )
    active = (
        model_router.get_active_route()
        if hasattr(model_router, "get_active_route")
        else None
    )

    return {
        "leon_core": "running",
        "provider": active.provider if active is not None else "unknown",
        "provider_status": "connected" if provider_available else "unavailable",
        "model": active.model if active is not None else "unknown",
        "model_available": model_ready,
        "memory": "connected" if memory_available else "unavailable",
    }


@app.get("/api/v1/models")
async def list_models(
    model_router: ModelRouter = Depends(get_model_router),
):
    active = model_router.get_active_route()
    providers_info: dict[str, dict[str, object]] = {}
    for name in model_router.list_providers():
        cfg = model_router.config.providers.get(name)
        providers_info[name] = {
            "enabled": cfg.enabled if cfg is not None else True,
            "is_local": cfg.is_local if cfg is not None else False,
            "default_model": cfg.default_model if cfg is not None else None,
            "models": list(cfg.models) if cfg is not None else [],
        }

    return {
        "active_provider": active.provider,
        "active_model": active.model,
        "providers": providers_info,
    }


class ActiveModelRequest(BaseModel):
    model: str = Field(min_length=1, max_length=128)
    provider: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model cannot be empty")
        return cleaned


@app.put("/api/v1/models/active")
async def set_active_model(
    payload: ActiveModelRequest,
    model_router: ModelRouter = Depends(get_model_router),
):
    try:
        route = model_router.set_active_model(
            payload.model,
            provider=payload.provider,
        )
    except (ProviderNotFoundError, ProviderDisabledError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "active_provider": route.provider,
        "active_model": route.model,
        "status": "updated",
    }


@app.get("/api/v1/languages")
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


@app.get(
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


@app.put(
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


@app.post(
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


@app.get("/api/v1/sessions")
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


@app.get("/api/v1/sessions/{session_id}/messages")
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


@app.get(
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


@app.put(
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


@app.post("/api/v1/chat", response_model=ChatResponse)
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
        session_lock = conversation_manager.get_session_lock(session_id)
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
        async with session_lock:
            session_language = conversation_manager.get_session_language(
                session_id
            )
            last_detected = conversation_manager.get_last_detected_language(
                session_id
            )
            resolution = language_service.resolve_for_turn(
                request.message,
                request_language=request_language,
                session_language=session_language,
                last_detected_language=last_detected,
            )

            messages = conversation_manager.build_messages(
                session_id,
                user_message=request.message,
            )

            generate_kwargs: dict[str, object] = {}
            if request.model is not None or request.provider is not None:
                generate_kwargs["model"] = request.model
                generate_kwargs["provider"] = request.provider
            if _accepts_kwarg(model_router.generate, "language_instruction"):
                generate_kwargs["language_instruction"] = resolution.instruction

            result = await model_router.generate(messages, **generate_kwargs)

            conversation_manager.add_message(
                session_id,
                role="user",
                content=request.message,
            )
            conversation_manager.add_message(
                session_id,
                role="assistant",
                content=result.content,
            )
            if (
                resolution.detected_language is not None
                and not resolution.is_ambiguous
            ):
                conversation_manager.set_last_detected_language(
                    session_id,
                    resolution.detected_language,
                )

        return ChatResponse(
            session_id=session_id,
            assistant=settings.app_name,
            message=result.content,
            model=result.model,
            provider=result.provider,
            status="success",
            language=resolution.response_language,
            detected_language=resolution.detected_language,
            language_source=resolution.source,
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


@app.delete(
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


def _serialize_document(doc) -> dict[str, object]:
    return {
        "doc_id": doc.doc_id,
        "filename": doc.filename,
        "source_path": doc.source_path,
        "file_type": doc.file_type,
        "file_size_bytes": doc.file_size_bytes,
        "content_hash": doc.content_hash,
        "page_count": doc.page_count,
        "chunk_count": doc.chunk_count,
        "title": doc.title,
        "warnings": list(doc.warnings),
        "created_at": doc.created_at.isoformat(),
        "updated_at": doc.updated_at.isoformat(),
    }


def _serialize_citation(citation) -> dict[str, object]:
    return {
        "citation_id": citation.citation_id,
        "doc_id": citation.doc_id,
        "filename": citation.filename,
        "title": citation.title,
        "chunk_id": citation.chunk_id,
        "chunk_index": citation.chunk_index,
        "page_number": citation.page_number,
        "section_title": citation.section_title,
        "excerpt": citation.excerpt,
        "score": citation.score,
    }


@app.post("/api/v1/knowledge/documents", status_code=201)
async def ingest_knowledge_document(
    payload: KnowledgeIngestRequest,
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    try:
        safe_path = _LOCAL_FILE_GUARD.validate_read_path(payload.file_path)
    except FileAccessDeniedError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error

    try:
        result = knowledge_service.ingest_file(
            safe_path,
            reindex=payload.reindex,
        )
    except UnsupportedFileTypeError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except (EmptyDocumentError, CorruptedDocumentError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except DuplicateDocumentError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except (EmbeddingError, KnowledgeStorageError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "document": _serialize_document(result.document),
        "chunks_indexed": result.chunks_indexed,
        "reindexed": result.reindexed,
        "warnings": list(result.warnings),
    }


@app.get("/api/v1/knowledge/documents")
async def list_knowledge_documents(
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    try:
        docs = knowledge_service.list_documents()
    except KnowledgeStorageError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "documents": [_serialize_document(doc) for doc in docs],
        "count": len(docs),
    }


@app.delete("/api/v1/knowledge/documents/{doc_id}")
async def delete_knowledge_document(
    doc_id: str,
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    try:
        deleted = knowledge_service.delete_document(doc_id)
    except KnowledgeStorageError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Knowledge document not found",
        )

    return {"doc_id": doc_id, "status": "deleted"}


@app.post("/api/v1/knowledge/documents/{doc_id}/reindex")
async def reindex_knowledge_document(
    doc_id: str,
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    try:
        result = knowledge_service.reindex_document(doc_id)
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (
        UnsupportedFileTypeError,
        EmptyDocumentError,
        CorruptedDocumentError,
    ) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except (EmbeddingError, KnowledgeStorageError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "document": _serialize_document(result.document),
        "chunks_indexed": result.chunks_indexed,
        "reindexed": result.reindexed,
        "warnings": list(result.warnings),
    }


@app.post("/api/v1/knowledge/search")
async def search_knowledge(
    payload: KnowledgeSearchRequest,
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    try:
        matches = knowledge_service.search(
            payload.query,
            top_k=payload.top_k,
            doc_ids=set(payload.doc_ids) if payload.doc_ids else None,
            min_score=payload.min_score,
        )
    except (EmbeddingError, KnowledgeStorageError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    citations = RAGPipeline.build_citations(matches)
    return {
        "query": payload.query,
        "results": [_serialize_citation(item) for item in citations],
        "count": len(citations),
    }


@app.post("/api/v1/knowledge/ask")
async def ask_knowledge(
    payload: KnowledgeAskRequest,
    model_router: ModelRouter = Depends(get_model_router),
    language_service: LanguageService = Depends(get_language_service),
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    try:
        request_language = language_service.normalize(
            payload.language,
            allow_auto=True,
        )
    except UnsupportedLanguageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    resolution = language_service.resolve_for_turn(
        payload.query,
        request_language=request_language,
    )

    pipeline = RAGPipeline(
        retriever=knowledge_service.retriever,
        model_router=model_router,
    )

    try:
        rag_answer = await pipeline.answer(
            payload.query,
            top_k=payload.top_k,
            doc_ids=set(payload.doc_ids) if payload.doc_ids else None,
            min_score=payload.min_score,
            language_instruction=resolution.instruction,
            model=payload.model,
            provider=payload.provider,
        )
    except (ProviderNotFoundError, ProviderDisabledError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except ProviderTimeoutError as error:
        raise HTTPException(status_code=504, detail=str(error)) from error
    except ModelRouterError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except (EmbeddingError, KnowledgeStorageError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "answer": rag_answer.answer,
        "grounded": rag_answer.grounded,
        "refused_no_sources": rag_answer.refused_no_sources,
        "sources": [_serialize_citation(c) for c in rag_answer.sources],
        "model": rag_answer.model,
        "provider": rag_answer.provider,
        "language": resolution.response_language,
        "injection_warnings": list(rag_answer.injection_warnings),
    }


class AgentStepInput(BaseModel):
    step_id: str | None = None
    description: str | None = None
    tool_name: str = Field(min_length=1, max_length=128)
    arguments: dict[str, object] = Field(default_factory=dict)
    max_retries: int | None = Field(default=None, ge=0, le=5)
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=60.0)
    fallback_tool: str | None = None
    fallback_arguments: dict[str, object] | None = None


class AgentTaskCreateRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=4000)
    agent_name: str | None = Field(default=None, min_length=1, max_length=64)
    steps: list[AgentStepInput] | None = None

    @field_validator("goal")
    @classmethod
    def validate_goal(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Goal cannot be empty or whitespace")
        return value


class ApprovalDecisionRequest(BaseModel):
    note: str | None = Field(default=None, max_length=500)


def _serialize_task_state(state) -> dict[str, object]:
    return {
        "task_id": state.task_id,
        "goal": state.goal,
        "agent_name": state.agent_name,
        "status": state.status.value,
        "current_step_index": state.current_step_index,
        "pending_approval_id": state.pending_approval_id,
        "final_output": state.final_output,
        "error": state.error,
        "injection_warnings": list(state.injection_warnings),
        "steps": [
            {
                "step_id": s.step_id,
                "description": s.description,
                "tool_name": s.tool_name,
                "status": s.status.value,
                "attempts": s.attempts,
                "approval_id": s.approval_id,
                "error": s.error,
                "output_text": s.result.output_text if s.result else None,
            }
            for s in state.plan.steps
        ],
    }


def _serialize_approval(req) -> dict[str, object]:
    return {
        "approval_id": req.approval_id,
        "task_id": req.task_id,
        "step_id": req.step_id,
        "tool_name": req.tool_name,
        "access_mode": req.access_mode.value,
        "arguments": req.arguments,
        "reason": req.reason,
        "status": req.status.value,
    }


@app.get("/api/v1/agents")
async def list_agents(
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    return {
        "agents": [
            {
                "name": agent.name,
                "description": agent.description,
                "allowed_tools": sorted(agent.allowed_tools),
            }
            for agent in orchestrator.list_agents()
        ],
        "tools": [
            {
                "name": spec.name,
                "description": spec.description,
                "access_mode": spec.access_mode.value,
                "requires_confirmation": spec.requires_confirmation,
            }
            for spec in orchestrator.registry.list_tools()
        ],
    }


@app.post("/api/v1/agents/tasks", status_code=201)
async def run_agent_task(
    payload: AgentTaskCreateRequest,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    steps_payload = (
        [step.model_dump(exclude_none=True) for step in payload.steps]
        if payload.steps is not None
        else None
    )
    try:
        state = await orchestrator.run_task(
            payload.goal,
            agent_name=payload.agent_name,
            steps=steps_payload,
        )
    except AgentDisabledError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ForbiddenActionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except PlanValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return _serialize_task_state(state)


class AgentDisableRequest(BaseModel):
    reason: str = Field(
        default="Disabled via operator kill switch",
        min_length=1,
        max_length=256,
    )


@app.get("/api/v1/agents/status")
async def get_agents_status(
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    return {
        "enabled": orchestrator.is_enabled,
        "disabled_reason": orchestrator.disabled_reason,
        "pending_approvals": len(orchestrator.list_pending_approvals()),
        "total_tasks": len(orchestrator.list_tasks()),
    }


@app.post("/api/v1/agents/disable")
async def disable_agents(
    payload: AgentDisableRequest | None = Body(default=None),
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    reason = payload.reason if payload else "Disabled via operator kill switch"
    cancelled_ids = orchestrator.disable(reason=reason)
    return {
        "enabled": orchestrator.is_enabled,
        "disabled_reason": orchestrator.disabled_reason,
        "cancelled_task_ids": cancelled_ids,
    }


@app.post("/api/v1/agents/enable")
async def enable_agents(
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    orchestrator.enable()
    return {
        "enabled": orchestrator.is_enabled,
        "disabled_reason": orchestrator.disabled_reason,
    }


@app.get("/api/v1/agents/tasks")
async def list_agent_tasks(
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    tasks = orchestrator.list_tasks()
    return {
        "tasks": [_serialize_task_state(state) for state in reversed(tasks)],
        "count": len(tasks),
    }


@app.get("/api/v1/agents/tasks/{task_id}")
async def get_agent_task(
    task_id: str,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    try:
        state = orchestrator.get_task(task_id)
        records = orchestrator.get_task_history(task_id)
    except TaskNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    response = _serialize_task_state(state)
    response["history"] = [
        {
            "record_id": r.record_id,
            "step_id": r.step_id,
            "tool_name": r.tool_name,
            "attempt": r.attempt,
            "status": r.status.value,
            "duration_ms": r.duration_ms,
            "error": r.error,
            "injection_flags": list(r.injection_flags),
        }
        for r in records
    ]
    return response


@app.post("/api/v1/agents/tasks/{task_id}/cancel")
async def cancel_agent_task(
    task_id: str,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    try:
        state = orchestrator.cancel_task(task_id)
    except TaskNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return _serialize_task_state(state)


@app.get("/api/v1/agents/approvals")
async def list_pending_approvals(
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    pending = orchestrator.list_pending_approvals()
    return {
        "approvals": [_serialize_approval(req) for req in pending],
        "count": len(pending),
    }


@app.post("/api/v1/agents/approvals/{approval_id}/approve")
async def approve_agent_action(
    approval_id: str,
    payload: ApprovalDecisionRequest | None = Body(default=None),
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    try:
        state = await orchestrator.approve_and_resume(
            approval_id,
            note=payload.note if payload else None,
        )
    except AgentDisabledError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except TaskNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return _serialize_task_state(state)


@app.post("/api/v1/agents/approvals/{approval_id}/deny")
async def deny_agent_action(
    approval_id: str,
    payload: ApprovalDecisionRequest | None = Body(default=None),
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    try:
        state = orchestrator.deny_approval(
            approval_id,
            reason=payload.note if payload else None,
        )
    except TaskNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return _serialize_task_state(state)


class VoiceSessionCreateRequest(BaseModel):
    language: str = Field(default=DEFAULT_LANGUAGE, min_length=1, max_length=32)
    require_wake_word: bool = False
    chat_session_id: str | None = Field(default=None, min_length=1, max_length=128)


class VoiceTurnAudioRequest(BaseModel):
    audio_base64: str = Field(min_length=1)
    play_audio: bool = False


class SpeechSynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    language: str = Field(default=DEFAULT_LANGUAGE, min_length=1, max_length=32)
    speed: float = Field(default=1.0, gt=0.25, le=3.0)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text cannot be empty or whitespace")
        return value


def _serialize_voice_session(session) -> dict[str, object]:
    return {
        "voice_session_id": session.voice_session_id,
        "chat_session_id": session.chat_session_id,
        "language": session.language,
        "last_detected_language": session.last_detected_language,
        "require_wake_word": session.require_wake_word,
        "state": session.state.value,
        "turn_count": session.turn_count,
        "last_error": session.last_error,
    }


@app.get("/api/v1/speech/status")
async def speech_status(
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    budget = SpeechMemoryGuard().snapshot()
    return {
        "audio_input": {
            "backend": voice_manager.audio_input.backend_name,
            "available": voice_manager.audio_input.is_available(),
            "has_microphone": voice_manager.audio_input.has_microphone(),
        },
        "audio_output": {
            "backend": voice_manager.audio_output.backend_name,
            "available": voice_manager.audio_output.is_available(),
            "playing": voice_manager.audio_output.is_playing(),
        },
        "stt": {
            "engine": voice_manager.stt_engine.engine_name,
            "device": voice_manager.stt_engine.device,
            "available": voice_manager.stt_engine.is_available(),
            "supported_languages": list(voice_manager.stt_engine.supported_languages),
        },
        "tts": {
            "engine": voice_manager.tts_engine.engine_name,
            "device": voice_manager.tts_engine.device,
            "available": voice_manager.tts_engine.is_available(),
            "supported_languages": list(voice_manager.tts_engine.supported_languages),
        },
        "wake_words": list(voice_manager.wake_word_detector.wake_words),
        "hardware": {
            "available_ram_mb": budget.available_ram_mb,
            "free_vram_mb": budget.free_vram_mb,
        },
    }


@app.post("/api/v1/speech/sessions", status_code=201)
async def create_voice_session(
    payload: VoiceSessionCreateRequest | None = Body(default=None),
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    req = payload or VoiceSessionCreateRequest()
    try:
        session = voice_manager.create_session(
            language=req.language,
            require_wake_word=req.require_wake_word,
            chat_session_id=req.chat_session_id,
        )
    except UnsupportedLanguageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return _serialize_voice_session(session)


@app.post("/api/v1/speech/sessions/{voice_session_id}/turn")
async def process_voice_turn(
    voice_session_id: str,
    payload: VoiceTurnAudioRequest,
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    try:
        wav_bytes = base64.b64decode(payload.audio_base64, validate=True)
    except Exception as error:
        raise HTTPException(
            status_code=422,
            detail="audio_base64 must be valid base64-encoded WAV data",
        ) from error

    try:
        turn = await voice_manager.process_audio_turn(
            voice_session_id,
            AudioClip(wav_bytes=wav_bytes, source="api"),
            play_audio=payload.play_audio,
        )
    except VoiceSessionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except AudioQualityError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (MicrophoneNotFoundError, AudioDeviceError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (STTError, TTSError, SpeechError) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    return {
        "voice_session_id": turn.voice_session_id,
        "chat_session_id": turn.chat_session_id,
        "transcript": turn.transcript,
        "response_text": turn.response_text,
        "detected_language": turn.detected_language,
        "response_language": turn.response_language,
        "wake_word_detected": turn.wake_word_detected,
        "skipped_no_wake_word": turn.skipped_no_wake_word,
        "playback_completed": turn.playback_completed,
        "interrupted": turn.interrupted,
        "warnings": list(turn.warnings),
        "audio_base64": (
            base64.b64encode(turn.audio.wav_bytes).decode("ascii")
            if turn.audio is not None
            else None
        ),
        "tts_engine": turn.audio.engine if turn.audio is not None else None,
        "tts_duration_seconds": (
            turn.audio.duration_seconds if turn.audio is not None else None
        ),
    }


@app.post("/api/v1/speech/sessions/{voice_session_id}/stop")
async def stop_voice_playback(
    voice_session_id: str,
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    try:
        session = await voice_manager.stop_playback(voice_session_id)
    except VoiceSessionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return _serialize_voice_session(session)


@app.post("/api/v1/speech/sessions/{voice_session_id}/restart")
async def restart_voice_session(
    voice_session_id: str,
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    try:
        session = await voice_manager.restart_session(voice_session_id)
    except VoiceSessionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return _serialize_voice_session(session)


@app.delete("/api/v1/speech/sessions/{voice_session_id}")
async def delete_voice_session(
    voice_session_id: str,
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    deleted = voice_manager.delete_session(voice_session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Voice session not found")
    return {"voice_session_id": voice_session_id, "status": "deleted"}


@app.post("/api/v1/speech/synthesize")
async def synthesize_speech(
    payload: SpeechSynthesizeRequest,
    language_service: LanguageService = Depends(get_language_service),
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    try:
        lang = language_service.normalize(payload.language, allow_auto=True)
    except UnsupportedLanguageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    if lang == DEFAULT_LANGUAGE:
        detected = language_service.detect(payload.text).detected_language
        lang = detected or "en"

    try:
        synthesized = await voice_manager.tts_engine.synthesize(
            payload.text,
            language=lang,
            speed=payload.speed,
        )
    except TTSError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    return {
        "language": synthesized.language,
        "engine": synthesized.engine,
        "voice": synthesized.voice,
        "sample_rate": synthesized.sample_rate,
        "duration_seconds": synthesized.duration_seconds,
        "audio_base64": base64.b64encode(synthesized.wav_bytes).decode("ascii"),
    }


class VoiceListenRequest(BaseModel):
    duration_seconds: float = Field(default=4.0, gt=0.25, le=30.0)
    play_audio: bool = True


@app.post("/api/v1/speech/sessions/{voice_session_id}/listen")
async def listen_voice_turn(
    voice_session_id: str,
    payload: VoiceListenRequest | None = Body(default=None),
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    req = payload or VoiceListenRequest()
    try:
        turn = await voice_manager.listen_and_respond(
            voice_session_id,
            duration_seconds=req.duration_seconds,
            play_audio=req.play_audio,
        )
    except VoiceSessionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except AudioQualityError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (MicrophoneNotFoundError, AudioDeviceError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (STTError, TTSError, SpeechError) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    return {
        "voice_session_id": turn.voice_session_id,
        "chat_session_id": turn.chat_session_id,
        "transcript": turn.transcript,
        "response_text": turn.response_text,
        "detected_language": turn.detected_language,
        "response_language": turn.response_language,
        "wake_word_detected": turn.wake_word_detected,
        "skipped_no_wake_word": turn.skipped_no_wake_word,
        "playback_completed": turn.playback_completed,
        "interrupted": turn.interrupted,
        "warnings": list(turn.warnings),
    }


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


def _serialize_memory_entry(entry) -> dict[str, object]:
    return {
        "memory_id": entry.memory_id,
        "category": entry.category,
        "content": entry.content,
        "importance": entry.importance,
        "source_session_id": entry.source_session_id,
        "tags": list(entry.tags),
        "is_confirmed": entry.is_confirmed,
        "created_at": entry.created_at.isoformat(),
        "updated_at": entry.updated_at.isoformat(),
    }


@app.get("/api/v1/memory/stats")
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


@app.get("/api/v1/memory/consent")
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


@app.put("/api/v1/memory/consent")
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


@app.get("/api/v1/memory/entries")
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
        "entries": [_serialize_memory_entry(item) for item in entries],
        "count": len(entries),
    }


@app.post("/api/v1/memory/entries", status_code=201)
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

    return _serialize_memory_entry(entry)


@app.put("/api/v1/memory/entries/{memory_id}")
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

    return _serialize_memory_entry(entry)


@app.delete("/api/v1/memory/entries/{memory_id}")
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


# --- Vision API (Stage 9) ---


class VisionAnalyzeRequest(BaseModel):
    file_path: str | None = Field(default=None, min_length=1, max_length=4096)
    image_base64: str | None = Field(default=None, min_length=1)
    filename: str | None = Field(default=None, min_length=1, max_length=256)
    prompt: str | None = Field(default=None, max_length=2000)
    language: str = Field(default=DEFAULT_LANGUAGE, min_length=1, max_length=32)
    model: str | None = Field(default=None, min_length=1, max_length=128)


class VisionChatRequest(VisionAnalyzeRequest):
    message: str = Field(min_length=1, max_length=20000)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    chat_model: str | None = Field(default=None, min_length=1, max_length=128)
    chat_provider: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("message")
    @classmethod
    def validate_vision_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be empty or whitespace")
        return value


def _serialize_vision_result(result) -> dict[str, object]:
    return {
        "metadata": {
            "width": result.metadata.width,
            "height": result.metadata.height,
            "format": result.metadata.format.value,
            "mime_type": result.metadata.mime_type,
            "mode": result.metadata.mode,
            "size_bytes": result.metadata.size_bytes,
            "sha256": result.metadata.sha256,
            "filename": result.metadata.filename,
            "aspect_ratio": result.metadata.aspect_ratio,
            "orientation": result.metadata.orientation,
        },
        "features": {
            "dominant_colors": list(result.features.dominant_colors),
            "mean_rgb": list(result.features.mean_rgb),
            "brightness": result.features.brightness,
            "contrast": result.features.contrast,
            "aspect_ratio": result.features.aspect_ratio,
            "orientation": result.features.orientation,
            "has_alpha": result.features.has_alpha,
            "tags": list(result.features.tags),
            "model_features": result.features.model_features,
        },
        "description": {
            "summary": result.description.summary,
            "details": list(result.description.details),
            "objects_mentioned": list(result.description.objects_mentioned),
            "text_in_image": result.description.text_in_image,
            "model": result.description.model,
            "provider": result.description.provider,
            "language": result.description.language,
        },
        "conversation_context": result.conversation_context,
        "warnings": list(result.warnings),
    }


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
            safe_path = _LOCAL_FILE_GUARD.validate_read_path(payload.file_path)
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


@app.get("/api/v1/vision/status")
async def vision_status(
    vision_service: VisionService = Depends(get_vision_service),
):
    return await vision_service.status()


@app.post("/api/v1/vision/analyze")
async def vision_analyze(
    payload: VisionAnalyzeRequest,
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

    result = await _run_vision_analysis(
        payload,
        vision_service,
        canonical_language,
    )
    return _serialize_vision_result(result)


@app.post("/api/v1/vision/chat")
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
        session_lock = conversation_manager.get_session_lock(session_id)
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
        async with session_lock:
            session_language = conversation_manager.get_session_language(
                session_id
            )
            last_detected = conversation_manager.get_last_detected_language(
                session_id
            )
            resolution = language_service.resolve_for_turn(
                payload.message,
                request_language=request_language,
                session_language=session_language,
                last_detected_language=last_detected,
            )

            messages = conversation_manager.build_messages(
                session_id,
                user_message=combined_user_input,
            )
            generate_kwargs: dict[str, object] = {}
            if payload.chat_model is not None or payload.chat_provider is not None:
                generate_kwargs["model"] = payload.chat_model
                generate_kwargs["provider"] = payload.chat_provider
            if _accepts_kwarg(model_router.generate, "language_instruction"):
                generate_kwargs["language_instruction"] = resolution.instruction

            chat_result = await model_router.generate(messages, **generate_kwargs)

            conversation_manager.add_message(
                session_id,
                role="user",
                content=combined_user_input,
            )
            conversation_manager.add_message(
                session_id,
                role="assistant",
                content=chat_result.content,
            )
            if (
                resolution.detected_language is not None
                and not resolution.is_ambiguous
            ):
                conversation_manager.set_last_detected_language(
                    session_id,
                    resolution.detected_language,
                )

        return {
            "session_id": session_id,
            "assistant": settings.app_name,
            "message": chat_result.content,
            "model": chat_result.model,
            "provider": chat_result.provider,
            "language": resolution.response_language,
            "vision": _serialize_vision_result(vision_result),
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


# --- Integrations API (Stage 9) ---


class IntegrationExecuteRequest(BaseModel):
    operation: str = Field(min_length=1, max_length=128)
    payload: dict[str, object] = Field(default_factory=dict)
    is_write: bool = False
    approved: bool = False

    @field_validator("operation")
    @classmethod
    def validate_operation(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("operation cannot be empty")
        return cleaned


@app.get("/api/v1/integrations")
async def list_integrations(
    manager: IntegrationManager = Depends(get_integration_manager),
):
    items = manager.list_integrations()
    return {"integrations": items, "count": len(items)}


@app.get("/api/v1/integrations/health")
async def integrations_health(
    manager: IntegrationManager = Depends(get_integration_manager),
):
    checks = await manager.health_check_all()
    return {
        "integrations": [
            {
                "integration_id": item.integration_id,
                "kind": item.kind.value,
                "status": item.status.value,
                "message": item.message,
                "latency_ms": item.latency_ms,
            }
            for item in checks
        ],
        "count": len(checks),
    }


@app.post("/api/v1/integrations/{integration_id}/execute")
async def execute_integration(
    integration_id: str,
    body: IntegrationExecuteRequest,
    manager: IntegrationManager = Depends(get_integration_manager),
):
    try:
        result = await manager.execute(
            integration_id,
            IntegrationRequest(
                operation=body.operation,
                payload=dict(body.payload),
                is_write=body.is_write,
                approved=body.approved,
            ),
        )
    except IntegrationNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except IntegrationPermissionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except IntegrationConfigError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except IntegrationResourceError as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    except IntegrationResponseError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except IntegrationUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except IntegrationTimeoutError as error:
        raise HTTPException(status_code=504, detail=str(error)) from error

    return {
        "integration_id": result.integration_id,
        "kind": result.kind.value,
        "operation": result.operation,
        "success": result.success,
        "data": result.data,
        "status_code": result.status_code,
        "latency_ms": result.latency_ms,
        "metadata": result.metadata,
    }


# --- System Reliability: Integrity, Backup & Recovery API (Stage 10) ---


class BackupCreateRequest(BaseModel):
    label: str | None = Field(default=None, min_length=1, max_length=32)


def _serialize_manifest(manifest) -> dict[str, object]:
    return {
        "backup_id": manifest.backup_id,
        "created_at": manifest.created_at,
        "files": [
            {
                "name": rec.name,
                "filename": rec.filename,
                "size_bytes": rec.size_bytes,
                "sha256": rec.sha256,
            }
            for rec in manifest.files
        ],
    }


@app.get("/api/v1/system/integrity")
async def system_database_integrity(
    settings: Settings = Depends(get_settings),
):
    memory_report = check_database_integrity(settings.resolved_memory_db_path)
    knowledge_report = check_database_integrity(
        settings.resolved_knowledge_db_path
    )
    return {
        "healthy": memory_report.healthy and knowledge_report.healthy,
        "databases": {
            "memory": {
                "exists": memory_report.exists,
                "healthy": memory_report.healthy,
                "detail": memory_report.detail,
            },
            "knowledge": {
                "exists": knowledge_report.exists,
                "healthy": knowledge_report.healthy,
                "detail": knowledge_report.detail,
            },
        },
    }


@app.post("/api/v1/system/backups", status_code=201)
async def create_system_backup(
    payload: BackupCreateRequest | None = Body(default=None),
    settings: Settings = Depends(get_settings),
    backup_manager: DatabaseBackupManager = Depends(get_backup_manager),
):
    try:
        manifest = backup_manager.create_backup(
            {
                "memory": settings.resolved_memory_db_path,
                "knowledge": settings.resolved_knowledge_db_path,
            },
            label=payload.label if payload else None,
        )
    except BackupIntegrityError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except BackupError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    return _serialize_manifest(manifest)


@app.get("/api/v1/system/backups")
async def list_system_backups(
    backup_manager: DatabaseBackupManager = Depends(get_backup_manager),
):
    manifests = backup_manager.list_backups()
    return {
        "backups": [_serialize_manifest(m) for m in manifests],
        "count": len(manifests),
    }


@app.post("/api/v1/system/backups/{backup_id}/verify")
async def verify_system_backup(
    backup_id: str,
    backup_manager: DatabaseBackupManager = Depends(get_backup_manager),
):
    try:
        manifest = backup_manager.verify_backup(backup_id)
    except BackupNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except BackupIntegrityError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except BackupError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {"valid": True, **_serialize_manifest(manifest)}


@app.post("/api/v1/system/backups/{backup_id}/restore")
async def restore_system_backup(
    backup_id: str,
    request: Request,
    settings: Settings = Depends(get_settings),
    backup_manager: DatabaseBackupManager = Depends(get_backup_manager),
):
    # Verify backup BEFORE closing live services
    try:
        backup_manager.verify_backup(backup_id)
    except BackupNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except BackupIntegrityError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except BackupError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    app_state = request.app.state
    old_memory: MemoryService | None = getattr(app_state, "memory_service", None)
    old_knowledge: KnowledgeService | None = getattr(
        app_state, "knowledge_service", None
    )

    if old_memory is not None:
        old_memory.close()
    if old_knowledge is not None:
        old_knowledge.close()

    try:
        outcome = backup_manager.restore_backup(
            backup_id,
            {
                "memory": settings.resolved_memory_db_path,
                "knowledge": settings.resolved_knowledge_db_path,
            },
            quarantine_existing=True,
        )
    except BackupIntegrityError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except BackupError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    # Re-initialize services cleanly on restored DBs
    new_memory_repo = SQLiteMemoryRepository(settings.resolved_memory_db_path)
    new_memory_service = MemoryService(
        new_memory_repo,
        max_context_messages=settings.max_conversation_messages,
        max_context_chars=settings.max_context_chars,
    )
    new_memory_service.initialize()
    app_state.memory_service = new_memory_service

    new_vector_store = SQLiteVectorStore(settings.resolved_knowledge_db_path)
    new_knowledge_service = KnowledgeService(
        vector_store=new_vector_store,
        max_file_size_bytes=settings.knowledge_max_file_mb * 1024 * 1024,
    )
    new_knowledge_service.initialize()
    app_state.knowledge_service = new_knowledge_service

    app_state.conversation_manager = ConversationManager(
        max_messages=settings.max_conversation_messages,
        max_sessions=settings.max_sessions,
        max_context_chars=settings.max_context_chars,
        memory_service=new_memory_service,
    )
    app_state.language_service = LanguageService(
        registry=load_language_registry(
            config_path=settings.resolved_languages_config_path,
        ),
        memory_service=new_memory_service,
    )
    app_state.agent_orchestrator = build_default_agent_orchestrator(
        settings.resolved_agent_workspace_path,
        knowledge_service=new_knowledge_service,
        model_router=app_state.model_router,
        memory_service=new_memory_service,
    )

    return {"status": "restored", **outcome}
