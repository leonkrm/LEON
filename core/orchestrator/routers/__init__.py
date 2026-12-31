from core.orchestrator.routers.agents import router as agents_router
from core.orchestrator.routers.conversation import router as conversation_router
from core.orchestrator.routers.integrations import router as integrations_router
from core.orchestrator.routers.knowledge import router as knowledge_router
from core.orchestrator.routers.language import router as language_router
from core.orchestrator.routers.memory import router as memory_router
from core.orchestrator.routers.reliability import router as reliability_router
from core.orchestrator.routers.speech import router as speech_router
from core.orchestrator.routers.system import router as system_router
from core.orchestrator.routers.vision import router as vision_router


ALL_ROUTERS = (
    system_router,
    language_router,
    conversation_router,
    knowledge_router,
    agents_router,
    speech_router,
    memory_router,
    vision_router,
    integrations_router,
    reliability_router,
)

__all__ = [
    "ALL_ROUTERS",
    "agents_router",
    "conversation_router",
    "integrations_router",
    "knowledge_router",
    "language_router",
    "memory_router",
    "reliability_router",
    "speech_router",
    "system_router",
    "vision_router",
]
