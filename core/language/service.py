from typing import TYPE_CHECKING

from core.language.detector import LanguageDetector
from core.language.models import (
    DEFAULT_LANGUAGE,
    LanguageDetectionResult,
    LanguageResolution,
)
from core.language.prompt_builder import build_language_instruction
from core.language.registry import LanguageRegistry, load_language_registry

if TYPE_CHECKING:
    from modules.memory.service import MemoryService


USER_PREFERRED_LANGUAGE_KEY = "language.preferred"


class LanguageService:
    """Central language detection, preference storage, and policy resolution."""

    def __init__(
        self,
        *,
        registry: LanguageRegistry | None = None,
        detector: LanguageDetector | None = None,
        memory_service: "MemoryService | None" = None,
    ) -> None:
        self.registry = registry or load_language_registry()
        self.detector = detector or LanguageDetector(self.registry)
        self.memory_service = memory_service
        self._fallback_user_language: str = DEFAULT_LANGUAGE

    def normalize(
        self,
        language: str | None,
        *,
        allow_auto: bool = True,
    ) -> str:
        return self.registry.normalize(language, allow_auto=allow_auto)

    def get_user_language(self) -> str:
        if self.memory_service is not None:
            pref = self.memory_service.get_preference(USER_PREFERRED_LANGUAGE_KEY)
            if pref is not None and self.registry.is_supported(pref.value):
                return self.registry.normalize(pref.value, allow_auto=True)
            return DEFAULT_LANGUAGE

        return self._fallback_user_language

    def set_user_language(self, language: str) -> str:
        canonical = self.registry.normalize(language, allow_auto=True)
        if self.memory_service is not None:
            self.memory_service.set_preference(
                USER_PREFERRED_LANGUAGE_KEY,
                canonical,
                value_type="str",
            )
        else:
            self._fallback_user_language = canonical
        return canonical

    def detect(self, text: str) -> LanguageDetectionResult:
        return self.detector.detect(text)

    def resolve_for_turn(
        self,
        text: str,
        *,
        request_language: str | None = None,
        session_language: str = DEFAULT_LANGUAGE,
        last_detected_language: str | None = None,
    ) -> LanguageResolution:
        canonical_request = self.registry.normalize(
            request_language,
            allow_auto=True,
        )
        canonical_session = self.registry.normalize(
            session_language,
            allow_auto=True,
        )
        user_language = self.get_user_language()
        detection = self.detect(text)

        # Strict precedence:
        # 1. Explicit language in current request
        # 2. Explicitly fixed session language (never overwritten by auto-detection)
        # 3. Explicitly fixed user preference (never overwritten by auto-detection)
        # 4. Auto-detected language of current message
        # 5. Last detected language in current session (for short/ambiguous turns)
        # 6. Default 'auto' fallback
        if canonical_request != DEFAULT_LANGUAGE:
            response_language = canonical_request
            source = "explicit_request"
            session_locked = True
        elif canonical_session != DEFAULT_LANGUAGE:
            response_language = canonical_session
            source = "session_preference"
            session_locked = True
        elif user_language != DEFAULT_LANGUAGE:
            response_language = user_language
            source = "user_preference"
            session_locked = True
        elif (
            detection.detected_language is not None
            and not detection.is_ambiguous
            and self.registry.is_supported(detection.detected_language)
        ):
            response_language = detection.detected_language
            source = "detected"
            session_locked = False
        elif (
            last_detected_language is not None
            and last_detected_language != DEFAULT_LANGUAGE
            and self.registry.is_supported(last_detected_language)
        ):
            response_language = self.registry.normalize(
                last_detected_language,
                allow_auto=False,
            )
            source = "session_context"
            session_locked = False
        else:
            response_language = DEFAULT_LANGUAGE
            source = "default_fallback"
            session_locked = False

        instruction = build_language_instruction(
            response_language=response_language,
            detection=detection,
            source=source,
            session_locked=session_locked,
            registry=self.registry,
        )

        return LanguageResolution(
            response_language=response_language,
            detected_language=detection.detected_language,
            detected_languages=detection.detected_languages,
            confidence=detection.confidence,
            is_mixed=detection.is_mixed,
            is_ambiguous=detection.is_ambiguous,
            is_short=detection.is_short,
            source=source,
            session_locked=session_locked,
            instruction=instruction,
        )
