from core.language import (
    DEFAULT_LANGUAGE,
    LanguageResolution,
    LanguageService,
)
from modules.speech.models import TranscriptionResult


class SpeechLanguageBridge:
    """Integrates STT language cues with LEON's Stage 4 LanguageService policy.

    Explicitly locked session or user language preferences are never overwritten
    by STT auto-detection.
    """

    def __init__(self, language_service: LanguageService | None = None) -> None:
        self.language_service = language_service or LanguageService()

    def resolve_speech_turn(
        self,
        transcription: TranscriptionResult,
        *,
        request_language: str = DEFAULT_LANGUAGE,
        session_language: str = DEFAULT_LANGUAGE,
        last_detected_language: str | None = None,
    ) -> LanguageResolution:
        # Use STT language as an auxiliary fallback context only when text detector is ambiguous.
        fallback_context = last_detected_language
        if (
            fallback_context is None
            and transcription.detected_language
            and transcription.confidence >= 0.7
            and self.language_service.registry.is_supported(
                transcription.detected_language
            )
        ):
            fallback_context = self.language_service.normalize(
                transcription.detected_language,
                allow_auto=False,
            )

        return self.language_service.resolve_for_turn(
            transcription.text,
            request_language=request_language,
            session_language=session_language,
            last_detected_language=fallback_context,
        )
