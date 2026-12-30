import os
from pathlib import Path
from typing import Any

import yaml

from core.config import PROJECT_ROOT
from core.language.exceptions import UnsupportedLanguageError
from core.language.models import DEFAULT_LANGUAGE, LanguageDefinition


DEFAULT_LANGUAGES_CONFIG_PATH = PROJECT_ROOT / "configs" / "languages.yaml"


def build_default_language_definitions() -> tuple[LanguageDefinition, ...]:
    return (
        LanguageDefinition(
            code="ru",
            name="Russian",
            native_name="Русский",
            enabled=True,
            status="active",
            script_hint="cyrillic",
            aliases=("ru", "rus", "russian", "русский", "ru-ru"),
        ),
        LanguageDefinition(
            code="kk",
            name="Kazakh",
            native_name="Қазақша",
            enabled=True,
            status="active",
            script_hint="cyrillic_kazakh",
            aliases=(
                "kk",
                "kaz",
                "kz",
                "kazakh",
                "қазақша",
                "қазақ",
                "казахский",
                "kk-kz",
            ),
        ),
        LanguageDefinition(
            code="en",
            name="English",
            native_name="English",
            enabled=True,
            status="active",
            script_hint="latin",
            aliases=("en", "eng", "english", "английский", "en-us", "en-gb"),
        ),
        LanguageDefinition(
            code="ko",
            name="Korean",
            native_name="한국어",
            enabled=True,
            status="active",
            script_hint="hangul",
            aliases=("ko", "kor", "kr", "korean", "한국어", "корейский", "ko-kr"),
        ),
        LanguageDefinition(
            code="zh",
            name="Chinese",
            native_name="中文",
            enabled=True,
            status="active",
            script_hint="hanzi",
            aliases=(
                "zh",
                "zho",
                "chi",
                "cn",
                "chinese",
                "中文",
                "китайский",
                "zh-cn",
                "zh-hans",
                "zh-hant",
                "zh-tw",
            ),
        ),
        LanguageDefinition(
            code="uz",
            name="Uzbek",
            native_name="Oʻzbekcha",
            enabled=False,
            status="planned",
            script_hint="latin_cyrillic",
            aliases=("uz", "uzb", "uzbek", "o'zbek", "ўзбек", "узбекский", "uz-uz"),
        ),
    )


class LanguageRegistry:
    """Extensible registry of supported and planned LEON languages."""

    def __init__(
        self,
        definitions: tuple[LanguageDefinition, ...] | list[LanguageDefinition] | None = None,
    ) -> None:
        self._definitions: dict[str, LanguageDefinition] = {}
        self._alias_map: dict[str, str] = {}

        for definition in (
            definitions
            if definitions is not None
            else build_default_language_definitions()
        ):
            self.register_language(definition)

    def register_language(self, definition: LanguageDefinition) -> None:
        code = definition.code.strip().lower()
        if not code:
            raise ValueError("Language code cannot be empty")

        normalized_aliases = tuple(
            dict.fromkeys(
                [code, *(alias.strip().lower() for alias in definition.aliases if alias.strip())]
            )
        )
        stored = LanguageDefinition(
            code=code,
            name=definition.name.strip(),
            native_name=definition.native_name.strip(),
            enabled=definition.enabled,
            status=definition.status.strip() or ("active" if definition.enabled else "planned"),
            script_hint=definition.script_hint.strip() or "generic",
            aliases=normalized_aliases,
        )
        self._definitions[code] = stored
        for alias in normalized_aliases:
            self._alias_map[alias] = code

    def supported_codes(self) -> tuple[str, ...]:
        return tuple(
            code for code, item in self._definitions.items() if item.enabled
        )

    def planned_codes(self) -> tuple[str, ...]:
        return tuple(
            code for code, item in self._definitions.items() if not item.enabled
        )

    def list_languages(
        self,
        *,
        include_planned: bool = False,
    ) -> list[LanguageDefinition]:
        return [
            item
            for item in self._definitions.values()
            if include_planned or item.enabled
        ]

    def get(self, code: str) -> LanguageDefinition:
        canonical = self.normalize(code, allow_auto=False)
        return self._definitions[canonical]

    def is_supported(self, raw: str | None) -> bool:
        if raw is None:
            return False
        cleaned = raw.strip().lower()
        if cleaned == DEFAULT_LANGUAGE:
            return True
        code = self._alias_map.get(cleaned)
        return code is not None and self._definitions[code].enabled

    def normalize(
        self,
        raw: str | None,
        *,
        allow_auto: bool = True,
    ) -> str:
        if raw is None:
            if allow_auto:
                return DEFAULT_LANGUAGE
            raise UnsupportedLanguageError("Language cannot be empty")

        cleaned = raw.strip().lower()
        if not cleaned:
            raise UnsupportedLanguageError("Language cannot be empty")

        if cleaned == DEFAULT_LANGUAGE:
            if allow_auto:
                return DEFAULT_LANGUAGE
            raise UnsupportedLanguageError(
                "'auto' is not a concrete target language"
            )

        code = self._alias_map.get(cleaned)
        if code is None:
            supported = ", ".join(self.supported_codes())
            raise UnsupportedLanguageError(
                f"Unsupported language '{raw}'. Supported languages: {supported}"
            )

        definition = self._definitions[code]
        if not definition.enabled:
            supported = ", ".join(self.supported_codes())
            raise UnsupportedLanguageError(
                f"Language '{code}' ({definition.name}) is planned for future "
                f"support and not enabled yet. Active languages: {supported}"
            )

        return code


def load_language_registry(
    *,
    config_path: str | Path | None = None,
) -> LanguageRegistry:
    raw_path = config_path or os.getenv("LEON_LANGUAGES_CONFIG")
    if raw_path:
        path = Path(raw_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
    else:
        path = DEFAULT_LANGUAGES_CONFIG_PATH

    if not path.exists():
        return LanguageRegistry()

    with path.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle) or {}

    raw_languages = data.get("languages")
    if not isinstance(raw_languages, dict) or not raw_languages:
        return LanguageRegistry()

    definitions: list[LanguageDefinition] = []
    for code, entry in raw_languages.items():
        if not isinstance(entry, dict):
            continue
        aliases = tuple(
            str(alias).strip()
            for alias in (entry.get("aliases") or ())
            if str(alias).strip()
        )
        definitions.append(
            LanguageDefinition(
                code=str(code).strip().lower(),
                name=str(entry.get("name", code)).strip(),
                native_name=str(entry.get("native_name", code)).strip(),
                enabled=bool(entry.get("enabled", True)),
                status=str(
                    entry.get(
                        "status",
                        "active" if entry.get("enabled", True) else "planned",
                    )
                ).strip(),
                script_hint=str(entry.get("script_hint", "generic")).strip(),
                aliases=aliases,
            )
        )

    return LanguageRegistry(definitions)
