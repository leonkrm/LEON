from pathlib import Path

import pytest

from modules.memory import (
    MemoryConsentError,
    MemoryNotFoundError,
    MemoryService,
    MemoryValidationError,
    REDACTED_PLACEHOLDER,
    SQLiteMemoryRepository,
    SecretDetectedError,
)


def _create_service(tmp_path: Path, **kwargs: object) -> MemoryService:
    repo = SQLiteMemoryRepository(tmp_path / "service.db")
    service = MemoryService(repo, **kwargs)  # type: ignore[arg-type]
    service.initialize()
    return service


def test_context_size_control_by_message_count_and_char_budget(
    tmp_path: Path,
) -> None:
    service = _create_service(
        tmp_path,
        max_context_messages=4,
        max_context_chars=200,
    )
    try:
        session = service.create_session(language="ru")
        service.add_message(session.session_id, "user", "a" * 80)
        service.add_message(session.session_id, "assistant", "b" * 80)
        service.add_message(session.session_id, "user", "c" * 80)
        service.add_message(session.session_id, "assistant", "d" * 80)

        # Full history is preserved on disk (4 messages).
        assert len(service.get_history(session.session_id)) == 4

        # Context window respects max_context_chars=200 (only latest 2 fit: 80 + 80 <= 200).
        context = service.get_context_messages(session.session_id)
        assert [m["content"] for m in context] == ["c" * 80, "d" * 80]

        # Pending user turn is always included and older messages trimmed to fit budget.
        pending = service.build_context_messages(
            session.session_id,
            user_message="e" * 150,
            max_chars=200,
        )
        assert [m["content"] for m in pending] == ["e" * 150]
    finally:
        service.close()


def test_user_controlled_memory_consent_and_selection(tmp_path: Path) -> None:
    service = _create_service(tmp_path)
    try:
        session = service.create_session(language="ru")

        # Default consent: explicit memory allowed, auto-extraction OFF, confirmation required.
        consent = service.get_consent_settings()
        assert consent.allow_long_term_memory is True
        assert consent.allow_auto_extraction is False
        assert consent.require_explicit_confirmation is True

        # Everyday noise and questions produce zero candidates.
        assert service.select_memory_candidates("Привет!") == []
        assert service.select_memory_candidates("Какая сегодня погода?") == []

        # High-signal message produces a candidate, but is NOT auto-saved by default.
        candidates, saved = service.evaluate_message_for_long_term_memory(
            "Запомни, что я предпочитаю Python 3.13 и FastAPI.",
            source_session_id=session.session_id,
        )
        assert len(candidates) >= 1
        assert saved == []
        assert service.list_memories() == []

        # User explicitly confirms and saves a memory.
        created = service.add_memory(
            candidates[0].content,
            category=candidates[0].category,
            importance=candidates[0].importance,
            source_session_id=session.session_id,
            tags=candidates[0].tags,
        )
        assert created.is_confirmed is True
        assert len(service.search_memories("FastAPI")) == 1

        # User disables long-term memory -> both explicit add and evaluation are blocked.
        updated_consent = service.update_consent_settings(
            allow_long_term_memory=False
        )
        assert updated_consent.allow_long_term_memory is False

        with pytest.raises(MemoryConsentError):
            service.add_memory("Новое воспоминание")

        c_disabled, s_disabled = service.evaluate_message_for_long_term_memory(
            "Меня зовут Леон."
        )
        assert c_disabled == [] and s_disabled == []

        # User explicitly opts in to auto-extraction without confirmation.
        service.update_consent_settings(
            allow_long_term_memory=True,
            allow_auto_extraction=True,
            require_explicit_confirmation=False,
        )
        c_auto, s_auto = service.evaluate_message_for_long_term_memory(
            "Меня зовут Леон.",
            source_session_id=session.session_id,
        )
        assert len(c_auto) == 1
        assert len(s_auto) == 1
        assert any("Леон" in m.content for m in service.list_memories())
    finally:
        service.close()


def test_secrets_are_never_stored_in_plaintext(tmp_path: Path) -> None:
    db_file = tmp_path / "secrets_guard.db"
    repo = SQLiteMemoryRepository(db_file)
    service = MemoryService(repo)
    service.initialize()
    try:
        secret_key = "sk-proj-superSecretTokenValue1234567890"
        session = service.create_session()

        # Long-term memory rejects plaintext secrets.
        with pytest.raises(SecretDetectedError):
            service.add_memory(f"Мой ключ OpenAI: {secret_key}")

        # Preferences reject both secret values and secret-like key names.
        with pytest.raises(SecretDetectedError):
            service.set_preference("openai_api_key", "some-value")

        with pytest.raises(SecretDetectedError):
            service.set_preference("notes.misc", f"token={secret_key}")

        # Metadata rejects secret-like keys and plaintext secrets.
        with pytest.raises(SecretDetectedError):
            service.set_metadata("db_password", "my-super-password")

        # Conversation history redacts secrets before writing to SQLite.
        saved_msg = service.add_message(
            session.session_id,
            "user",
            f"Вот мой ключ {secret_key}, проверь формат",
        )
        assert secret_key not in saved_msg.content
        assert REDACTED_PLACEHOLDER in saved_msg.content

        # MemorySelector ignores messages containing secrets.
        assert (
            service.select_memory_candidates(
                f"Запомни, что мой ключ {secret_key}"
            )
            == []
        )
    finally:
        service.close()

    # Verify raw SQLite bytes on disk contain ZERO occurrences of the plaintext secret.
    raw_bytes = db_file.read_bytes()
    assert secret_key.encode("utf-8") not in raw_bytes


def test_service_crud_updates_and_validation_errors(tmp_path: Path) -> None:
    service = _create_service(tmp_path)
    try:
        mem = service.add_memory("Изучаю архитектуру LEON", category="goal", importance=3)
        updated = service.update_memory(
            mem.memory_id,
            content="Изучаю архитектуру LEON и SQLite",
            importance=5,
            tags=("leon", "SQLite", "leon"),
        )
        assert updated.importance == 5
        assert updated.tags == ("leon", "sqlite")

        assert service.delete_memory(mem.memory_id) is True
        with pytest.raises(MemoryNotFoundError):
            service.get_memory(mem.memory_id)

        with pytest.raises(MemoryValidationError):
            service.add_memory("   ")

        with pytest.raises(MemoryValidationError):
            service.add_memory("Valid", category="invalid_cat")

        with pytest.raises(MemoryValidationError):
            service.add_memory("Valid", importance=9)

        with pytest.raises(MemoryValidationError):
            service.search_memories("   ")
    finally:
        service.close()
