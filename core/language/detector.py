import re
from typing import Any

from core.language.models import LanguageDetectionResult
from core.language.registry import LanguageRegistry


_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_CODE_FENCE_PATTERN = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_PATTERN = re.compile(r"`[^`]+`")
_WORD_TOKEN_PATTERN = re.compile(r"[^\W\d_]+", re.UNICODE)
_CLAUSE_SPLIT_PATTERN = re.compile(r"[.!?\n;]+|,\s+")

_KAZAKH_SPECIFIC_CHARS = frozenset("әғқңөұүһіӘҒҚҢӨҰҮҺІ")

_AMBIGUOUS_NEUTRAL_TOKENS = frozenset(
    {
        "ok",
        "okay",
        "k",
        "hmm",
        "hm",
        "uh",
        "lol",
        "api",
        "sql",
        "http",
        "https",
        "json",
        "yaml",
        "xml",
        "html",
        "css",
        "git",
        "cpu",
        "gpu",
        "ram",
        "vram",
        "ai",
        "llm",
        "rag",
        "cli",
        "gui",
        "sdk",
        "ui",
        "ux",
        "id",
        "url",
        "python",
        "fastapi",
        "ollama",
        "docker",
        "linux",
        "fedora",
        "leon",
        "test",
    }
)

_SHORT_WORD_LEXICON: dict[str, frozenset[str]] = {
    "ru": frozenset(
        {
            "привет",
            "здравствуй",
            "здравствуйте",
            "да",
            "нет",
            "спасибо",
            "пока",
            "пожалуйста",
            "хорошо",
            "понятно",
            "ясно",
            "помоги",
            "помощь",
            "ладно",
            "отлично",
            "круто",
            "добрый",
            "утро",
            "вечер",
        }
    ),
    "kk": frozenset(
        {
            "сәлем",
            "салем",
            "сәлеметсіз",
            "иә",
            "ия",
            "жоқ",
            "жок",
            "рақмет",
            "рахмет",
            "жақсы",
            "жаксы",
            "түсінікті",
            "көмектес",
            "қош",
            "қалайсың",
            "калайсын",
            "қалайсыз",
            "бүгін",
            "досым",
        }
    ),
    "en": frozenset(
        {
            "hi",
            "hey",
            "hello",
            "yes",
            "no",
            "yeah",
            "yep",
            "nope",
            "thanks",
            "thank",
            "bye",
            "help",
            "sure",
            "great",
            "good",
            "please",
            "sorry",
            "nice",
            "morning",
            "evening",
        }
    ),
}

_ISO_TO_LINGUA_ENUM: dict[str, str] = {
    "ru": "RUSSIAN",
    "kk": "KAZAKH",
    "en": "ENGLISH",
    "ko": "KOREAN",
    "zh": "CHINESE",
    "uz": "UZBEK",
}

_HANGUL_WEIGHT = 2.5
_HANZI_WEIGHT = 3.5
_CYRILLIC_WEIGHT = 1.0
_LATIN_WEIGHT = 1.0
_LATIN_TECH_TERMS_ONLY_FACTOR = 0.35

_ENGLISH_PROSE_MARKERS = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "can",
        "could",
        "would",
        "should",
        "please",
        "you",
        "your",
        "my",
        "we",
        "how",
        "what",
        "why",
        "when",
        "where",
        "translate",
        "explain",
        "help",
        "this",
        "that",
        "these",
        "those",
        "into",
        "from",
        "and",
        "but",
        "not",
        "do",
        "does",
        "did",
        "have",
        "has",
        "want",
        "need",
        "tell",
        "show",
        "write",
        "give",
        "make",
        "about",
        "me",
    }
)


def _is_hangul(char: str) -> bool:
    code = ord(char)
    return (
        0xAC00 <= code <= 0xD7A3
        or 0x1100 <= code <= 0x11FF
        or 0x3130 <= code <= 0x318F
    )


def _is_hanzi(char: str) -> bool:
    code = ord(char)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
    )


def _is_cyrillic(char: str) -> bool:
    code = ord(char)
    return 0x0400 <= code <= 0x04FF


def _is_latin(char: str) -> bool:
    code = ord(char)
    return (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A)


def _strip_non_prose(text: str) -> str:
    cleaned = _CODE_FENCE_PATTERN.sub(" ", text)
    cleaned = _INLINE_CODE_PATTERN.sub(" ", cleaned)
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned if cleaned else " ".join(text.split())


def _count_scripts(text: str) -> dict[str, int]:
    counts = {
        "hangul": 0,
        "hanzi": 0,
        "cyrillic": 0,
        "kazakh_specific": 0,
        "latin": 0,
    }
    for char in text:
        if _is_hangul(char):
            counts["hangul"] += 1
        elif _is_hanzi(char):
            counts["hanzi"] += 1
        elif _is_cyrillic(char):
            counts["cyrillic"] += 1
            if char in _KAZAKH_SPECIFIC_CHARS:
                counts["kazakh_specific"] += 1
        elif _is_latin(char):
            counts["latin"] += 1
    return counts


class LanguageDetector:
    """Hybrid deterministic + lingua-language-detector engine for LEON."""

    def __init__(self, registry: LanguageRegistry | None = None) -> None:
        self.registry = registry or LanguageRegistry()
        self._lingua_all: Any | None = None
        self._lingua_cyrillic: Any | None = None
        self._lingua_to_iso: dict[Any, str] = {}
        self._initialized_codes: tuple[str, ...] = ()

    def _ensure_lingua(self) -> None:
        active_codes = self.registry.supported_codes()
        if self._lingua_all is not None and active_codes == self._initialized_codes:
            return

        from lingua import Language, LanguageDetectorBuilder

        active_lingua_langs = []
        mapping: dict[Any, str] = {}
        for code in active_codes:
            enum_name = _ISO_TO_LINGUA_ENUM.get(code)
            if enum_name and hasattr(Language, enum_name):
                lang_enum = getattr(Language, enum_name)
                active_lingua_langs.append(lang_enum)
                mapping[lang_enum] = code

        if len(active_lingua_langs) >= 2:
            self._lingua_all = LanguageDetectorBuilder.from_languages(
                *active_lingua_langs
            ).build()
        else:
            self._lingua_all = None

        cyrillic_langs = [
            lang
            for lang in active_lingua_langs
            if mapping.get(lang) in {"ru", "kk"}
        ]
        if len(cyrillic_langs) >= 2:
            self._lingua_cyrillic = LanguageDetectorBuilder.from_languages(
                *cyrillic_langs
            ).build()
        else:
            self._lingua_cyrillic = None

        self._lingua_to_iso = mapping
        self._initialized_codes = active_codes

    def _lingua_scores(
        self,
        text: str,
        *,
        cyrillic_only: bool = False,
    ) -> dict[str, float]:
        self._ensure_lingua()
        detector = self._lingua_cyrillic if cyrillic_only else self._lingua_all
        if detector is None:
            return {}

        scores: dict[str, float] = {}
        for item in detector.compute_language_confidence_values(text):
            code = self._lingua_to_iso.get(item.language)
            if code is not None:
                scores[code] = round(float(item.value), 4)
        return scores

    def _classify_cyrillic_segment(
        self,
        text: str,
        *,
        kazakh_specific_count: int,
    ) -> tuple[str, float, dict[str, float]]:
        tokens = [tok.lower() for tok in _WORD_TOKEN_PATTERN.findall(text)]
        kk_hits = sum(1 for tok in tokens if tok in _SHORT_WORD_LEXICON["kk"])
        ru_hits = sum(1 for tok in tokens if tok in _SHORT_WORD_LEXICON["ru"])

        scores = self._lingua_scores(text, cyrillic_only=True)

        if kazakh_specific_count > 0:
            kk_score = max(scores.get("kk", 0.0), 0.92)
            ru_score = round(1.0 - kk_score, 4)
            return "kk", kk_score, {"kk": kk_score, "ru": ru_score}

        if kk_hits > ru_hits and len(tokens) <= 4:
            return "kk", 0.88, {"kk": 0.88, "ru": 0.12}
        if ru_hits > kk_hits and len(tokens) <= 4:
            return "ru", 0.88, {"ru": 0.88, "kk": 0.12}

        if scores:
            best_code, best_score = max(scores.items(), key=lambda pair: pair[1])
            return best_code, best_score, scores

        return "ru", 0.5, {"ru": 0.5}

    def _detect_cyrillic_mix(
        self,
        text: str,
        *,
        kazakh_specific_count: int,
    ) -> LanguageDetectionResult | None:
        clauses = [
            part.strip()
            for part in _CLAUSE_SPLIT_PATTERN.split(text)
            if len(_WORD_TOKEN_PATTERN.findall(part)) >= 2
        ]
        if len(clauses) < 2:
            return None

        weights: dict[str, float] = {"ru": 0.0, "kk": 0.0}
        for clause in clauses:
            clause_scripts = _count_scripts(clause)
            if clause_scripts["cyrillic"] == 0:
                continue
            code, conf, _ = self._classify_cyrillic_segment(
                clause,
                kazakh_specific_count=clause_scripts["kazakh_specific"],
            )
            if conf >= 0.72:
                weights[code] += float(clause_scripts["cyrillic"])

        if weights["ru"] >= 6.0 and weights["kk"] >= 6.0:
            total = weights["ru"] + weights["kk"]
            ordered = sorted(
                ((code, w / total) for code, w in weights.items() if w > 0),
                key=lambda item: item[1],
                reverse=True,
            )
            dominant_code, dominant_share = ordered[0]
            return LanguageDetectionResult(
                detected_language=dominant_code,
                confidence=round(dominant_share, 4),
                detected_languages=tuple(code for code, _ in ordered),
                is_mixed=True,
                is_ambiguous=False,
                is_short=False,
                scores={code: round(share, 4) for code, share in ordered},
                method="hybrid_mixed",
            )

        return None

    def detect(self, text: str) -> LanguageDetectionResult:
        raw = text.strip()
        if not raw:
            return LanguageDetectionResult(
                detected_language=None,
                confidence=0.0,
                is_ambiguous=True,
                is_short=True,
                method="ambiguous",
            )

        prose = _strip_non_prose(raw)
        scripts = _count_scripts(prose)
        total_letters = (
            scripts["hangul"]
            + scripts["hanzi"]
            + scripts["cyrillic"]
            + scripts["latin"]
        )

        if total_letters == 0:
            return LanguageDetectionResult(
                detected_language=None,
                confidence=0.0,
                is_ambiguous=True,
                is_short=True,
                method="ambiguous",
            )

        tokens = [tok.lower() for tok in _WORD_TOKEN_PATTERN.findall(prose)]
        weighted_total = (
            scripts["hangul"] * _HANGUL_WEIGHT
            + scripts["hanzi"] * _HANZI_WEIGHT
            + scripts["cyrillic"] * _CYRILLIC_WEIGHT
            + scripts["latin"] * _LATIN_WEIGHT
        )
        is_short = weighted_total < 12.0 or (len(tokens) <= 2 and total_letters <= 10)

        # Short neutral / technical tokens (e.g. "ok", "API", "SQL", "a") are ambiguous.
        if (
            scripts["hangul"] == 0
            and scripts["hanzi"] == 0
            and scripts["cyrillic"] == 0
            and tokens
            and (
                all(tok in _AMBIGUOUS_NEUTRAL_TOKENS for tok in tokens)
                or (len(tokens) == 1 and len(tokens[0]) == 1)
            )
        ):
            return LanguageDetectionResult(
                detected_language=None,
                confidence=0.0,
                is_ambiguous=True,
                is_short=True,
                method="ambiguous",
            )

        # Check multi-script presence (e.g., Russian + English, Korean + English, Chinese + English).
        active_buckets: dict[str, float] = {}
        if scripts["hangul"] > 0 and self.registry.is_supported("ko"):
            active_buckets["ko"] = scripts["hangul"] * _HANGUL_WEIGHT
        if scripts["hanzi"] > 0 and self.registry.is_supported("zh"):
            active_buckets["zh"] = scripts["hanzi"] * _HANZI_WEIGHT
        if scripts["cyrillic"] > 0:
            cyrillic_only_text = " ".join(
                tok
                for tok in _WORD_TOKEN_PATTERN.findall(prose)
                if any(_is_cyrillic(ch) for ch in tok)
            )
            cyr_code, _, _ = self._classify_cyrillic_segment(
                cyrillic_only_text or prose,
                kazakh_specific_count=scripts["kazakh_specific"],
            )
            if self.registry.is_supported(cyr_code):
                active_buckets[cyr_code] = scripts["cyrillic"] * _CYRILLIC_WEIGHT
        if scripts["latin"] > 0 and self.registry.is_supported("en"):
            latin_tokens = [
                tok.lower()
                for tok in _WORD_TOKEN_PATTERN.findall(prose)
                if all(_is_latin(ch) for ch in tok)
            ]
            has_non_latin = (
                scripts["hangul"] > 0
                or scripts["hanzi"] > 0
                or scripts["cyrillic"] > 0
            )
            has_english_prose = any(
                tok in _ENGLISH_PROSE_MARKERS for tok in latin_tokens
            )
            latin_factor = (
                _LATIN_TECH_TERMS_ONLY_FACTOR
                if (has_non_latin and not has_english_prose)
                else 1.0
            )
            active_buckets["en"] = scripts["latin"] * _LATIN_WEIGHT * latin_factor

        if len(active_buckets) >= 2:
            total_w = sum(active_buckets.values())
            ordered = sorted(
                ((code, weight / total_w) for code, weight in active_buckets.items()),
                key=lambda item: item[1],
                reverse=True,
            )
            dominant_code, dominant_share = ordered[0]
            # Treat as mixed when the secondary language has meaningful weight (>= 2 chars).
            secondary_present = len(ordered) >= 2 and active_buckets[ordered[1][0]] >= 2.0
            return LanguageDetectionResult(
                detected_language=dominant_code,
                confidence=round(max(dominant_share, 0.55), 4),
                detected_languages=tuple(code for code, _ in ordered),
                is_mixed=secondary_present,
                is_ambiguous=False,
                is_short=is_short,
                scores={code: round(share, 4) for code, share in ordered},
                method="hybrid_mixed",
            )

        # Pure Hangul -> Korean (even 1-2 characters like "네", "안녕").
        if scripts["hangul"] > 0 and self.registry.is_supported("ko"):
            return LanguageDetectionResult(
                detected_language="ko",
                confidence=0.99,
                detected_languages=("ko",),
                is_mixed=False,
                is_ambiguous=False,
                is_short=is_short,
                scores={"ko": 0.99},
                method="script",
            )

        # Pure Hanzi -> Chinese (even 1-2 characters like "好", "你好").
        if scripts["hanzi"] > 0 and self.registry.is_supported("zh"):
            return LanguageDetectionResult(
                detected_language="zh",
                confidence=0.99,
                detected_languages=("zh",),
                is_mixed=False,
                is_ambiguous=False,
                is_short=is_short,
                scores={"zh": 0.99},
                method="script",
            )

        # Pure Cyrillic -> Russian vs Kazakh (including same-script ru+kk mix).
        if scripts["cyrillic"] > 0:
            if scripts["kazakh_specific"] > 0:
                mixed_cyr = self._detect_cyrillic_mix(
                    prose,
                    kazakh_specific_count=scripts["kazakh_specific"],
                )
                if mixed_cyr is not None:
                    return mixed_cyr

            code, conf, scores = self._classify_cyrillic_segment(
                prose,
                kazakh_specific_count=scripts["kazakh_specific"],
            )
            if is_short and conf < 0.55:
                return LanguageDetectionResult(
                    detected_language=None,
                    confidence=conf,
                    detected_languages=tuple(scores.keys()),
                    is_mixed=False,
                    is_ambiguous=True,
                    is_short=True,
                    scores=scores,
                    method="ambiguous",
                )
            method = (
                "script"
                if scripts["kazakh_specific"] > 0
                else ("lexicon" if conf == 0.88 else "lingua")
            )
            return LanguageDetectionResult(
                detected_language=code,
                confidence=conf,
                detected_languages=(code,),
                is_mixed=False,
                is_ambiguous=False,
                is_short=is_short,
                scores=scores,
                method=method,
            )

        # Pure Latin -> English (or ambiguous short Latin token).
        if len(tokens) <= 2 and any(tok in _SHORT_WORD_LEXICON["en"] for tok in tokens):
            return LanguageDetectionResult(
                detected_language="en",
                confidence=0.92,
                detected_languages=("en",),
                is_mixed=False,
                is_ambiguous=False,
                is_short=is_short,
                scores={"en": 0.92},
                method="lexicon",
            )

        scores = self._lingua_scores(prose)
        if scores:
            best_code, best_score = max(scores.items(), key=lambda pair: pair[1])
            if is_short and best_score < 0.6:
                return LanguageDetectionResult(
                    detected_language=None,
                    confidence=best_score,
                    detected_languages=tuple(scores.keys()),
                    is_mixed=False,
                    is_ambiguous=True,
                    is_short=True,
                    scores=scores,
                    method="ambiguous",
                )
            return LanguageDetectionResult(
                detected_language=best_code,
                confidence=best_score,
                detected_languages=(best_code,),
                is_mixed=False,
                is_ambiguous=False,
                is_short=is_short,
                scores=scores,
                method="lingua",
            )

        if self.registry.is_supported("en") and not is_short:
            return LanguageDetectionResult(
                detected_language="en",
                confidence=0.75,
                detected_languages=("en",),
                is_mixed=False,
                is_ambiguous=False,
                is_short=False,
                scores={"en": 0.75},
                method="script",
            )

        return LanguageDetectionResult(
            detected_language=None,
            confidence=0.0,
            is_ambiguous=True,
            is_short=is_short,
            method="ambiguous",
        )
