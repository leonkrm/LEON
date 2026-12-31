"""FastAPI lifespan and service composition for LEON Core Orchestrator."""

from contextlib import asynccontextmanager
import logging
from typing import Any

from fastapi import FastAPI

from core.config import Settings, load_settings
from core.conversation.manager import ConversationManager
from core.hardware import read_hardware_snapshot
from core.language import LanguageService, load_language_registry
from core.model_router import ModelRouter, load_router_config
from core.orchestrator.chat_service import accepts_kwarg
from core.reliability import DatabaseBackupManager
from modules.agent import build_default_agent_orchestrator
from modules.integrations import (
    IntegrationManager,
    build_default_integration_manager,
)
from modules.knowledge import KnowledgeService, SQLiteVectorStore
from modules.memory import MemoryService, SQLiteMemoryRepository
from modules.speech import (
    CoreReply,
    EspeakNGTTSEngine,
    FasterWhisperSTTEngine,
    HybridTTSEngine,
    PipeWireAudioInput,
    PipeWireAudioOutput,
    PiperTTSEngine,
    SpeechLanguageBridge,
    VoiceSessionManager,
)
from modules.vision import (
    ImageResourceLimits,
    OllamaVisionProvider,
    VisionResourceGuard,
    VisionResourceSnapshot,
    VisionService,
)


logger = logging.getLogger(__name__)

APP_VERSION = "1.0.0"

STATE_KEYS: tuple[str, ...] = (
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


def _vision_hardware_snapshot() -> VisionResourceSnapshot:
    snap = read_hardware_snapshot()
    return VisionResourceSnapshot(
        available_ram_mb=(
            snap.available_ram_mb if snap.available_ram_mb is not None else 4096
        ),
        free_vram_mb=snap.free_vram_mb,
    )


def _build_memory_service(settings: Settings) -> MemoryService:
    repository = SQLiteMemoryRepository(settings.resolved_memory_db_path)
    memory_service = MemoryService(
        repository,
        max_context_messages=settings.max_conversation_messages,
        max_context_chars=settings.max_context_chars,
    )
    memory_service.initialize()
    return memory_service


def _build_knowledge_service(settings: Settings) -> KnowledgeService:
    vector_store = SQLiteVectorStore(settings.resolved_knowledge_db_path)
    knowledge_service = KnowledgeService(
        vector_store=vector_store,
        max_file_size_bytes=settings.knowledge_max_file_mb * 1024 * 1024,
    )
    knowledge_service.initialize()
    return knowledge_service


def _build_language_service(
    settings: Settings,
    memory_service: MemoryService,
) -> LanguageService:
    registry = load_language_registry(
        config_path=settings.resolved_languages_config_path,
    )
    return LanguageService(
        registry=registry,
        memory_service=memory_service,
    )


def _build_conversation_manager(
    settings: Settings,
    memory_service: MemoryService,
) -> ConversationManager:
    return ConversationManager(
        max_messages=settings.max_conversation_messages,
        max_sessions=settings.max_sessions,
        max_context_chars=settings.max_context_chars,
        memory_service=memory_service,
    )


def rebuild_storage_dependent_services(
    app_state: Any,
    settings: Settings,
) -> None:
    """Re-initialize SQLite-backed services cleanly (used after backup restore)."""
    new_memory_service = _build_memory_service(settings)
    app_state.memory_service = new_memory_service

    new_knowledge_service = _build_knowledge_service(settings)
    app_state.knowledge_service = new_knowledge_service

    app_state.conversation_manager = _build_conversation_manager(
        settings,
        new_memory_service,
    )
    app_state.language_service = _build_language_service(
        settings,
        new_memory_service,
    )
    app_state.agent_orchestrator = build_default_agent_orchestrator(
        settings.resolved_agent_workspace_path,
        knowledge_service=new_knowledge_service,
        model_router=app_state.model_router,
        memory_service=new_memory_service,
    )


def ensure_state(app_instance: FastAPI) -> None:
    """Lazily initialize all LEON Core services on `app_instance.state`."""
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
        app_instance.state.memory_service = _build_memory_service(settings)

    if not hasattr(app_instance.state, "language_service"):
        app_instance.state.language_service = _build_language_service(
            settings,
            app_instance.state.memory_service,
        )

    if not hasattr(app_instance.state, "conversation_manager"):
        app_instance.state.conversation_manager = _build_conversation_manager(
            settings,
            app_instance.state.memory_service,
        )

    if not hasattr(app_instance.state, "knowledge_service"):
        app_instance.state.knowledge_service = _build_knowledge_service(
            settings
        )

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
                if accepts_kwarg(mr.generate, "language_instruction"):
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
            resource_guard=VisionResourceGuard(
                limits=vision_limits,
                snapshot_provider=_vision_hardware_snapshot,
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
    preexisting = {
        key for key in STATE_KEYS if hasattr(app_instance.state, key)
    }
    try:
        ensure_state(app_instance)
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

        for key in STATE_KEYS:
            if key not in preexisting and hasattr(app_instance.state, key):
                delattr(app_instance.state, key)
