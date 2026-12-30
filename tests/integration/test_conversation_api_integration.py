from collections.abc import Generator

from fastapi.testclient import TestClient
import pytest

from core.conversation.manager import ConversationManager, LEON_SYSTEM_PROMPT
from core.model_router.router import ModelResponse, OllamaError
from core.orchestrator.main import app, get_model_router


class StubModelRouter:
    """Deterministic ModelRouter substitute for offline integration tests."""

    def __init__(self) -> None:
        self.received_histories: list[list[dict[str, str]]] = []
        self.fail_next_with: Exception | None = None

    async def generate(self, messages: list[dict[str, str]]) -> ModelResponse:
        self.received_histories.append([dict(item) for item in messages])
        if self.fail_next_with is not None:
            error = self.fail_next_with
            self.fail_next_with = None
            raise error

        user_turns = [m["content"] for m in messages if m["role"] == "user"]
        reply = f"turn={len(user_turns)} | last={user_turns[-1]}"
        return ModelResponse(
            model="stub-model",
            provider="stub",
            content=reply,
        )

    async def health(self) -> bool:
        return True

    async def model_available(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


@pytest.fixture
def integration_client() -> Generator[tuple[TestClient, StubModelRouter], None, None]:
    stub_router = StubModelRouter()
    app.dependency_overrides[get_model_router] = lambda: stub_router
    # Reset app state so each integration test starts with a fresh ConversationManager.
    app.state.conversation_manager = ConversationManager(max_messages=6)

    try:
        with TestClient(app) as client:
            yield client, stub_router
    finally:
        app.dependency_overrides.clear()
        if hasattr(app.state, "conversation_manager"):
            delattr(app.state, "conversation_manager")


def test_full_multiturn_conversation_flow_and_deletion(
    integration_client: tuple[TestClient, StubModelRouter],
) -> None:
    client, stub_router = integration_client

    # Turn 1 creates a new session.
    r1 = client.post("/api/v1/chat", json={"message": "Меня зовут Леон"})
    assert r1.status_code == 200
    body1 = r1.json()
    session_id = body1["session_id"]
    assert body1["message"] == "turn=1 | last=Меня зовут Леон"
    assert body1["model"] == "stub-model"
    assert body1["provider"] == "stub"

    # Turn 2 continues the same session with previous context.
    r2 = client.post(
        "/api/v1/chat",
        json={"message": "Как меня зовут?", "session_id": session_id},
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["session_id"] == session_id
    assert body2["message"] == "turn=2 | last=Как меня зовут?"

    assert stub_router.received_histories[1] == [
        {"role": "system", "content": LEON_SYSTEM_PROMPT},
        {"role": "user", "content": "Меня зовут Леон"},
        {"role": "assistant", "content": "turn=1 | last=Меня зовут Леон"},
        {"role": "user", "content": "Как меня зовут?"},
    ]

    # Turn 3 continues the same session with two prior user/assistant pairs.
    r3 = client.post(
        "/api/v1/chat",
        json={"message": "Подведи итог", "session_id": session_id},
    )
    assert r3.status_code == 200
    assert r3.json()["session_id"] == session_id
    assert [m["role"] for m in stub_router.received_histories[2]] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]

    # Deleting session removes it and subsequent chat returns 404.
    del_resp = client.delete(f"/api/v1/sessions/{session_id}")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"session_id": session_id, "status": "deleted"}

    after_del = client.post(
        "/api/v1/chat",
        json={"message": "Проверка после удаления", "session_id": session_id},
    )
    assert after_del.status_code == 404


def test_session_isolation_and_explicit_creation(
    integration_client: tuple[TestClient, StubModelRouter],
) -> None:
    client, stub_router = integration_client

    s1_resp = client.post("/api/v1/sessions")
    assert s1_resp.status_code == 201
    s1 = s1_resp.json()["session_id"]

    r_s1 = client.post(
        "/api/v1/chat",
        json={"message": "Тема А", "session_id": s1, "language": "ru"},
    )
    assert r_s1.status_code == 200
    assert r_s1.json()["session_id"] == s1

    r_s2 = client.post("/api/v1/chat", json={"message": "Topic B", "language": "en"})
    assert r_s2.status_code == 200
    s2 = r_s2.json()["session_id"]
    assert s2 != s1

    # Session 2 must NOT contain messages from Session 1.
    assert stub_router.received_histories[1] == [
        {"role": "system", "content": LEON_SYSTEM_PROMPT},
        {"role": "user", "content": "Topic B"},
    ]

    # Session 1 still remembers only Session 1 history.
    r_s1_next = client.post(
        "/api/v1/chat",
        json={"message": "Продолжим Тему А", "session_id": s1},
    )
    assert r_s1_next.status_code == 200
    assert stub_router.received_histories[2] == [
        {"role": "system", "content": LEON_SYSTEM_PROMPT},
        {"role": "user", "content": "Тема А"},
        {"role": "assistant", "content": "turn=1 | last=Тема А"},
        {"role": "user", "content": "Продолжим Тему А"},
    ]


def test_unknown_session_and_model_error_recovery(
    integration_client: tuple[TestClient, StubModelRouter],
) -> None:
    client, stub_router = integration_client

    # Unknown session is rejected with 404.
    unknown_resp = client.post(
        "/api/v1/chat",
        json={"message": "Hi", "session_id": "does-not-exist"},
    )
    assert unknown_resp.status_code == 404
    assert stub_router.received_histories == []

    # Create valid session on turn 1.
    r1 = client.post("/api/v1/chat", json={"message": "Первый шаг"})
    assert r1.status_code == 200
    session_id = r1.json()["session_id"]

    # Turn 2 fails with OllamaError -> 502, history stays clean.
    stub_router.fail_next_with = OllamaError("Could not connect to Ollama")
    r2_fail = client.post(
        "/api/v1/chat",
        json={"message": "Сбойный шаг", "session_id": session_id},
    )
    assert r2_fail.status_code == 502

    # Turn 3 succeeds and only sees turn 1 + turn 3 (not the failed turn 2).
    r3_ok = client.post(
        "/api/v1/chat",
        json={"message": "Успешный шаг", "session_id": session_id},
    )
    assert r3_ok.status_code == 200
    assert stub_router.received_histories[-1] == [
        {"role": "system", "content": LEON_SYSTEM_PROMPT},
        {"role": "user", "content": "Первый шаг"},
        {"role": "assistant", "content": "turn=1 | last=Первый шаг"},
        {"role": "user", "content": "Успешный шаг"},
    ]
