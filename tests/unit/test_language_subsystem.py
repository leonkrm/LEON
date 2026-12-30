from pathlib import Path

import pytest

from core.language import (
    DEFAULT_LANGUAGE,
    LanguageDefinition,
    LanguageDetector,
    LanguageRegistry,
    LanguageService,
    UnsupportedLanguageError,
    load_language_registry,
)
from modules.memory import MemoryService, SQLiteMemoryRepository


def test_registry_supports_five_core_languages_and_plans_uzbek() -> None:
    registry = load_language_registry()

    assert registry.supported_codes() == ("ru", "kk", "en", "ko", "zh")
    assert "uz" in registry.planned_codes()

    # Alias normalization
    assert registry.normalize("RU-RU") == "ru"
    assert registry.normalize("kz") == "kk"
    assert registry.normalize("Қазақша") == "kk"
    assert registry.normalize("EN-US") == "en"
    assert registry.normalize("한국어") == "ko"
    assert registry.normalize("zh-CN") == "zh"
    assert registry.normalize("auto") == "auto"

    # Planned language 'uz' is rejected clearly until enabled
    with pytest.raises(UnsupportedLanguageError, match="planned"):
        registry.normalize("uz")

    with pytest.raises(UnsupportedLanguageError, match="Unsupported language"):
        registry.normalize("xx-invalid")

    # Extensibility: enabling Uzbek dynamically requires no code changes
    extensible = LanguageRegistry()
    extensible.register_language(
        LanguageDefinition(
            code="uz",
            name="Uzbek",
            native_name="Oʻzbekcha",
            enabled=True,
            status="active",
            aliases=("uz", "uzbek"),
        )
    )
    assert "uz" in extensible.supported_codes()
    assert extensible.normalize("uzbek") == "uz"


@pytest.mark.parametrize(
    ("text", "expected_code"),
    [
        # Russian
        ("Привет! Объясни, пожалуйста, как работает асинхронность в Python.", "ru"),
        ("Привет", "ru"),
        ("Спасибо большое", "ru"),
        # Kazakh (with Kazakh-specific Cyrillic and plain Cyrillic)
        ("Сәлем! Бүгін ауа райы қандай болады?", "kk"),
        ("Қазақ тілінде қысқаша түсіндіріп берші.", "kk"),
        ("Сәлем", "kk"),
        ("Рақмет", "kk"),
        ("Салем, калайсын?", "kk"),
        # English
        ("Hello! Could you explain how SQLite WAL mode works?", "en"),
        ("Hello", "en"),
        ("Thanks!", "en"),
        # Korean
        ("안녕하세요, 오늘 해야 할 작업 계획을 정리해 주세요.", "ko"),
        ("안녕", "ko"),
        ("네", "ko"),
        # Chinese
        ("你好，请帮我总结一下这个系统的核心架构。", "zh"),
        ("你好", "zh"),
        ("谢谢", "zh"),
    ],
)
def test_detector_all_five_languages(text: str, expected_code: str) -> None:
    detector = LanguageDetector(load_language_registry())
    result = detector.detect(text)

    assert result.detected_language == expected_code
    assert result.is_ambiguous is False
    assert result.confidence >= 0.55


@pytest.mark.parametrize(
    ("text", "expected_dominant", "expected_present"),
    [
        (
            "Привет, почини FastAPI endpoint в Python.",
            "ru",
            {"ru", "en"},
        ),
        (
            "Привет, помоги починить FastAPI endpoint в Python проекте.",
            "ru",
            {"ru", "en"},
        ),
        (
            "Сәлем, Python кодын debug жасауға көмектесші.",
            "kk",
            {"kk", "en"},
        ),
        (
            "안녕하세요, 이 Docker error 좀 확인해 주세요.",
            "ko",
            {"ko", "en"},
        ),
        (
            "你好，请帮我 review 这个 Python pull request。",
            "zh",
            {"zh", "en"},
        ),
        (
            "Can you translate 'привет мир' into English for me?",
            "en",
            {"en", "ru"},
        ),
        (
            "Бүгін жұмыс өте көп болды, бірақ бәрін сәтті аяқтадым, но я немного устал.",
            "kk",
            {"kk", "ru"},
        ),
        (
            "Бүгін жұмыс көп болды, но я всё равно успешно закончил важную задачу.",
            "ru",
            {"ru", "kk"},
        ),
    ],
)
def test_detector_mixed_language_messages(
    text: str,
    expected_dominant: str,
    expected_present: set[str],
) -> None:
    detector = LanguageDetector(load_language_registry())
    result = detector.detect(text)

    assert result.detected_language == expected_dominant
    assert result.is_mixed is True
    assert expected_present.issubset(set(result.detected_languages))


@pytest.mark.parametrize(
    "text",
    ["ok", "OK", "12345", "???", "👍", "API", "Python", "a", "..."],
)
def test_detector_short_and_ambiguous_messages(text: str) -> None:
    detector = LanguageDetector(load_language_registry())
    result = detector.detect(text)

    assert result.detected_language is None
    assert result.is_ambiguous is True
    assert result.is_short is True


def test_language_service_policy_and_persistent_user_preference(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "lang_prefs.db"
    repo = SQLiteMemoryRepository(db_path)
    memory = MemoryService(repo)
    memory.initialize()

    try:
        service = LanguageService(
            registry=load_language_registry(),
            memory_service=memory,
        )
        assert service.get_user_language() == DEFAULT_LANGUAGE

        # Auto mode: adapts per message, preserves context on ambiguous turn.
        r_ru = service.resolve_for_turn("Привет, давай обсудим проект.")
        assert r_ru.response_language == "ru"
        assert r_ru.source == "detected"
        assert r_ru.session_locked is False
        assert "Russian (Русский, code: ru)" in r_ru.instruction

        r_amb = service.resolve_for_turn("ok", last_detected_language="ru")
        assert r_amb.response_language == "ru"
        assert r_amb.source == "session_context"
        assert r_amb.is_ambiguous is True

        # Auto mode switches smoothly when user writes in Kazakh.
        r_kk = service.resolve_for_turn(
            "Сәлем, енді қазақша сөйлесейік.",
            last_detected_language="ru",
        )
        assert r_kk.response_language == "kk"
        assert r_kk.source == "detected"
        assert "Kazakh (Қазақша, code: kk)" in r_kk.instruction

        # Explicit session lock MUST NOT be overridden by incoming English text.
        r_locked = service.resolve_for_turn(
            "Hello, tell me about FastAPI.",
            session_language="kk",
        )
        assert r_locked.detected_language == "en"
        assert r_locked.response_language == "kk"
        assert r_locked.source == "session_preference"
        assert r_locked.session_locked is True
        assert "explicitly selected" in r_locked.instruction

        # Persisting user-level preference survives service/repo restart.
        assert service.set_user_language("Korean") == "ko"
    finally:
        memory.close()

    repo2 = SQLiteMemoryRepository(db_path)
    memory2 = MemoryService(repo2)
    memory2.initialize()
    try:
        service2 = LanguageService(
            registry=load_language_registry(),
            memory_service=memory2,
        )
        assert service2.get_user_language() == "ko"

        # Global user preference 'ko' holds even when user writes in Russian.
        r_user_pref = service2.resolve_for_turn("Привет, как дела?")
        assert r_user_pref.detected_language == "ru"
        assert r_user_pref.response_language == "ko"
        assert r_user_pref.source == "user_preference"
        assert r_user_pref.session_locked is True
    finally:
        memory2.close()
