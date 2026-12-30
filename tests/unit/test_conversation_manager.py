import pytest

from core.conversation.manager import (
    ConversationManager,
    DEFAULT_LANGUAGE,
    LEON_SYSTEM_PROMPT,
)


def test_session_lifecycle_and_system_prompt() -> None:
    manager = ConversationManager(max_messages=4)
    session_id = manager.create_session()

    assert manager.has_session(session_id) is True
    assert manager.get_session(session_id).language == DEFAULT_LANGUAGE

    manager.add_message(session_id, "user", "Привет, LEON!")
    manager.add_message(session_id, "assistant", "Привет! Чем помочь?")

    messages = manager.get_messages(session_id)
    assert len(messages) == 3
    assert messages[0] == {"role": "system", "content": LEON_SYSTEM_PROMPT}
    assert messages[1] == {"role": "user", "content": "Привет, LEON!"}
    assert messages[2] == {"role": "assistant", "content": "Привет! Чем помочь?"}

    # Returned messages must be copies so external mutation does not corrupt history.
    messages[1]["content"] = "mutated"
    assert manager.get_messages(session_id)[1]["content"] == "Привет, LEON!"

    assert manager.delete_session(session_id) is True
    assert manager.has_session(session_id) is False
    assert manager.delete_session(session_id) is False


def test_get_or_create_session_creates_when_none_and_rejects_unknown() -> None:
    manager = ConversationManager(max_messages=4)

    session_id = manager.get_or_create_session(None, language="RU")
    assert manager.has_session(session_id) is True
    assert manager.get_session(session_id).language == "ru"

    # Existing session is returned and keeps its language when 'auto' is passed.
    assert manager.get_or_create_session(session_id, language="auto") == session_id
    assert manager.get_session(session_id).language == "ru"

    # Explicit unknown session_id must NOT silently create a new session.
    session_count_before = len(manager.sessions)
    with pytest.raises(KeyError, match="Conversation session not found"):
        manager.get_or_create_session("unknown-session-id")

    assert len(manager.sessions) == session_count_before
    assert manager.has_session("unknown-session-id") is False


def test_build_messages_does_not_mutate_history() -> None:
    manager = ConversationManager(max_messages=4)
    session_id = manager.create_session(language="en")

    built = manager.build_messages(
        session_id,
        user_message="Hello",
    )

    assert len(built) == 2
    assert built[0] == {"role": "system", "content": LEON_SYSTEM_PROMPT}
    assert built[1] == {"role": "user", "content": "Hello"}
    # History remains unchanged until add_message is called.
    assert len(manager.get_messages(session_id)) == 1


def test_history_trimming_and_session_eviction() -> None:
    manager = ConversationManager(max_messages=2, max_sessions=2)
    s1 = manager.create_session()
    s2 = manager.create_session()

    manager.add_message(s1, "user", "m1")
    manager.add_message(s1, "assistant", "m2")
    manager.add_message(s1, "user", "m3")

    msgs = manager.get_messages(s1)
    assert [m["content"] for m in msgs[1:]] == ["m2", "m3"]

    # Touch s1 so s2 becomes the oldest session.
    assert manager.get_or_create_session(s1) == s1
    s3 = manager.create_session()

    assert s1 in manager.sessions
    assert s3 in manager.sessions
    assert s2 not in manager.sessions


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        ConversationManager(max_messages=1)

    with pytest.raises(ValueError):
        ConversationManager(max_sessions=0)

    manager = ConversationManager()
    session_id = manager.create_session()

    with pytest.raises(ValueError):
        manager.add_message(session_id, "system", "forbidden")

    with pytest.raises(ValueError):
        manager.add_message(session_id, "user", "   ")

    with pytest.raises(ValueError):
        manager.build_messages(session_id, "   ")

    with pytest.raises(KeyError):
        manager.get_messages("non-existent")
