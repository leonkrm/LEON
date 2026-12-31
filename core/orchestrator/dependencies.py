"""FastAPI dependency providers and shared request helpers for LEON Core."""

from fastapi import Request

from core.config import Settings
from core.conversation.manager import ConversationManager
from core.language import LanguageService
from core.model_router import ModelRouter
from core.orchestrator.lifespan import ensure_state
from core.reliability import DatabaseBackupManager
from core.security import SafeLocalFileGuard
from core.security.middleware import (
    extract_token_from_mapping,
    is_token_authorized,
)
from modules.agent import AgentOrchestrator
from modules.integrations import IntegrationManager
from modules.knowledge import KnowledgeService
from modules.memory import MemoryService
from modules.speech import VoiceSessionManager
from modules.vision import VisionService


LOCAL_FILE_GUARD = SafeLocalFileGuard()


def get_settings(request: Request) -> Settings:
    ensure_state(request.app)
    return request.app.state.settings


def get_model_router(request: Request) -> ModelRouter:
    ensure_state(request.app)
    return request.app.state.model_router


def get_memory_service(request: Request) -> MemoryService:
    ensure_state(request.app)
    return request.app.state.memory_service


def get_language_service(request: Request) -> LanguageService:
    ensure_state(request.app)
    return request.app.state.language_service


def get_conversation_manager(request: Request) -> ConversationManager:
    ensure_state(request.app)
    return request.app.state.conversation_manager


def get_knowledge_service(request: Request) -> KnowledgeService:
    ensure_state(request.app)
    return request.app.state.knowledge_service


def get_agent_orchestrator(request: Request) -> AgentOrchestrator:
    ensure_state(request.app)
    return request.app.state.agent_orchestrator


def get_voice_session_manager(request: Request) -> VoiceSessionManager:
    ensure_state(request.app)
    return request.app.state.voice_session_manager


def get_vision_service(request: Request) -> VisionService:
    ensure_state(request.app)
    return request.app.state.vision_service


def get_integration_manager(request: Request) -> IntegrationManager:
    ensure_state(request.app)
    return request.app.state.integration_manager


def get_backup_manager(request: Request) -> DatabaseBackupManager:
    ensure_state(request.app)
    return request.app.state.backup_manager


def is_privileged_status_caller(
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
