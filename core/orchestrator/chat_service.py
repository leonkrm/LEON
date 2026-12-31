"""Shared conversation turn execution helpers for Core Orchestrator routers."""

from dataclasses import dataclass
import inspect

from core.conversation.manager import ConversationManager
from core.language import LanguageResolution, LanguageService
from core.model_router import ModelRouter
from core.model_router.types import ModelResponse


def accepts_kwarg(func: object, kwarg: str) -> bool:
    """Return True if callable accepts `kwarg` explicitly or via `**kwargs`."""
    try:
        sig = inspect.signature(func)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    )


@dataclass(frozen=True)
class ConversationTurnOutcome:
    session_id: str
    response: ModelResponse
    resolution: LanguageResolution


async def execute_conversation_turn(
    *,
    conversation_manager: ConversationManager,
    language_service: LanguageService,
    model_router: ModelRouter,
    session_id: str,
    user_message: str,
    language_probe_text: str | None = None,
    request_language: str = "auto",
    model: str | None = None,
    provider: str | None = None,
) -> ConversationTurnOutcome:
    """Execute one serialized conversation turn under the session's async lock.

    Resolves turn language, builds full context messages, invokes ModelRouter,
    persists both user and assistant messages, and records detected language.
    """
    session_lock = conversation_manager.get_session_lock(session_id)
    probe_text = (
        language_probe_text
        if language_probe_text is not None
        else user_message
    )

    async with session_lock:
        session_language = conversation_manager.get_session_language(session_id)
        last_detected = conversation_manager.get_last_detected_language(
            session_id
        )
        resolution = language_service.resolve_for_turn(
            probe_text,
            request_language=request_language,
            session_language=session_language,
            last_detected_language=last_detected,
        )

        messages = conversation_manager.build_messages(
            session_id,
            user_message=user_message,
        )

        generate_kwargs: dict[str, object] = {}
        if model is not None or provider is not None:
            generate_kwargs["model"] = model
            generate_kwargs["provider"] = provider
        if accepts_kwarg(model_router.generate, "language_instruction"):
            generate_kwargs["language_instruction"] = resolution.instruction

        result = await model_router.generate(messages, **generate_kwargs)

        conversation_manager.add_message(
            session_id,
            role="user",
            content=user_message,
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

    return ConversationTurnOutcome(
        session_id=session_id,
        response=result,
        resolution=resolution,
    )
