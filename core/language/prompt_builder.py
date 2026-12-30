from core.language.models import DEFAULT_LANGUAGE, LanguageDetectionResult
from core.language.registry import LanguageRegistry


def build_language_instruction(
    *,
    response_language: str,
    detection: LanguageDetectionResult,
    source: str,
    session_locked: bool,
    registry: LanguageRegistry,
) -> str:
    """Build a deterministic, model-agnostic language instruction for ModelRouter."""
    lines: list[str] = ["Language policy for this response:"]

    if response_language == DEFAULT_LANGUAGE:
        lines.append(
            "- The input language is ambiguous; respond in the user's most "
            "recent conversation language while preserving full context."
        )
        return "\n".join(lines)

    lang = registry.get(response_language)
    lines.append(
        f"- Respond strictly in {lang.name} ({lang.native_name}, code: {lang.code})."
    )

    if session_locked:
        lines.append(
            "- The user explicitly selected this language preference. Keep "
            f"responding in {lang.name} even if the message quotes or uses "
            "another language, while preserving full conversation context."
        )
    else:
        lines.append(
            "- Preserve full context from earlier messages even when the "
            "conversation switches between languages."
        )

    if detection.is_mixed and len(detection.detected_languages) > 1:
        mixed_names = ", ".join(detection.detected_languages)
        lines.append(
            f"- The user's message mixes multiple languages ({mixed_names}). "
            f"Write your main explanation in {lang.name} and keep technical "
            "identifiers or quoted terms intact where appropriate."
        )

    if detection.is_ambiguous or source == "session_context":
        lines.append(
            "- The user's latest message is short or ambiguous; continue "
            f"naturally in {lang.name} based on prior conversation context."
        )

    return "\n".join(lines)
