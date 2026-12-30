from dataclasses import dataclass, field


DEFAULT_LANGUAGE = "auto"


@dataclass(frozen=True)
class LanguageDefinition:
    code: str
    name: str
    native_name: str
    enabled: bool = True
    status: str = "active"
    script_hint: str = "generic"
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class LanguageDetectionResult:
    detected_language: str | None
    confidence: float
    detected_languages: tuple[str, ...] = ()
    is_mixed: bool = False
    is_ambiguous: bool = False
    is_short: bool = False
    scores: dict[str, float] = field(default_factory=dict)
    method: str = "unknown"


@dataclass(frozen=True)
class LanguageResolution:
    response_language: str
    detected_language: str | None
    detected_languages: tuple[str, ...]
    confidence: float
    is_mixed: bool
    is_ambiguous: bool
    is_short: bool
    source: str
    session_locked: bool
    instruction: str
