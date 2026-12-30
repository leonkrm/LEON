import re
from typing import Protocol, runtime_checkable

from modules.speech.models import WakeWordDetection


DEFAULT_WAKE_WORDS: tuple[str, ...] = (
    "леон",
    "лёон",
    "лион",
    "leon",
    "레온",
    "莱昂",
    "里昂",
)

_LEADING_PUNCT = re.compile(r"^[\s,.:;!?¡¿—–，。：；！？、-]+")


@runtime_checkable
class WakeWordDetector(Protocol):
    """Interface for transcript-level or future acoustic wake word detectors."""

    @property
    def wake_words(self) -> tuple[str, ...]: ...

    def detect_in_text(self, transcript: str) -> WakeWordDetection: ...


class TranscriptWakeWordDetector:
    """Detects wake word 'Леон' (and multilingual equivalents) in transcribed speech.

    Prepared as the wake-word contract so a lightweight always-on acoustic
    detector (e.g. OpenWakeWord ONNX on CPU) can plug in later without
    changing VoiceSessionManager.
    """

    def __init__(
        self,
        wake_words: tuple[str, ...] | list[str] = DEFAULT_WAKE_WORDS,
        *,
        match_anywhere: bool = False,
    ) -> None:
        normalized = tuple(
            dict.fromkeys(w.strip().casefold() for w in wake_words if w.strip())
        )
        if not normalized:
            raise ValueError("wake_words cannot be empty")
        self._wake_words = normalized
        self.match_anywhere = match_anywhere

        escaped = "|".join(re.escape(w) for w in sorted(normalized, key=len, reverse=True))
        if match_anywhere:
            self._pattern = re.compile(
                rf"(?i)(?:^|[\s,.:;!?，。：；！？、])({escaped})(?:$|[\s,.:;!?，。：；！？、])"
            )
        else:
            self._pattern = re.compile(
                rf"(?i)^\s*(?:(?:эй|привет|сәлем|hey|hi|ok|окей)\s*[,，]?\s+)?({escaped})(?:$|[\s,.:;!?，。：；！？、]+)"
            )

    @property
    def wake_words(self) -> tuple[str, ...]:
        return self._wake_words

    def detect_in_text(self, transcript: str) -> WakeWordDetection:
        cleaned = transcript.strip()
        if not cleaned:
            return WakeWordDetection(
                detected=False,
                wake_word=None,
                command_text="",
                confidence=0.0,
            )

        match = self._pattern.search(cleaned)
        if match is None:
            return WakeWordDetection(
                detected=False,
                wake_word=None,
                command_text=cleaned,
                confidence=0.0,
            )

        matched_word = match.group(1).casefold()
        remainder = cleaned[match.end() :]
        command = _LEADING_PUNCT.sub("", remainder).strip()

        return WakeWordDetection(
            detected=True,
            wake_word=matched_word,
            command_text=command,
            confidence=0.95,
        )
