from collections.abc import Generator

from fastapi.testclient import TestClient
import pytest

from core.config import Settings
from core.conversation.manager import ConversationManager, LEON_SYSTEM_PROMPT
from core.model_router.router import (
    ModelResponse,
    OllamaError,
    ProviderDisabledError,
    ProviderNotFoundError,
    ProviderTimeoutError,
    RouteTarget,
)
from core.orchestrator.main import (
    app,
    get_conversation_manager,
    get_memory_service,
    get_model_router,
    get_settings,
)
from modules.memory import MemoryStorageError


class FakeMemoryService:
    def __init__(self, *, healthy: bool = True) -> None:
        self.healthy = healthy

    def health_check(self) -> bool:
        return self.healthy

    def close(self) -> None:
        return None


class FakeModelRouter:
    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self.calls: list[list[dict[str, str]]] = []
        self.route_overrides: list[tuple[str | None, str | None]] = []
        self.healthy = True
        self.has_model = True

    def get_active_route(self) -> RouteTarget:
        return RouteTarget(provider="ollama", model="qwen3:8b")

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        provider: str | None = None,
    ) -> ModelResponse:
        self.calls.append([dict(message) for message in messages])
        self.route_overrides.append((provider, model))
        if self.fail_with is not None:
            raise self.fail_with
        return ModelResponse(
            model=model or "qwen3:8b",
            provider=provider or "ollama",
            content=f"echo:{messages[-1]['content']}",
        )

    async def health(self) -> bool:
        return self.healthy

    async def model_available(self) -> bool:
        return self.has_model

    async def aclose(self) -> None:
        return None


@pytest.fixture
def client_bundle() -> Generator[
    tuple[TestClient, FakeModelRouter, ConversationManager],
    None,
    None,
]:
    settings = Settings(
        app_name="LEON",
        env="test",
        ollama_model="qwen3:8b",
        memory_db_path=":memory:",
    )
    router = FakeModelRouter()
    memory_service = FakeMemoryService()
    manager = ConversationManager(max_messages=10)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_model_router] = lambda: router
    app.dependency_overrides[get_memory_service] = lambda: memory_service
    app.dependency_overrides[get_conversation_manager] = lambda: manager

    try:
        with TestClient(app) as client:
            yield client, router, manager
    finally:
        app.dependency_overrides.clear()


def test_root_and_health(
    client_bundle: tuple[TestClient, FakeModelRouter, ConversationManager],
) -> None:
    client, router, _ = client_bundle

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json() == {
        "name": "LEON",
        "env": "test",
        "version": "1.0.0",
        "status": "running",
    }

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {
        "leon_core": "running",
        "provider": "ollama",
        "provider_status": "connected",
        "model": "qwen3:8b",
        "model_available": True,
        "memory": "connected",
    }

    router.healthy = False
    degraded_resp = client.get("/health")
    assert degraded_resp.status_code == 200
    assert degraded_resp.json()["provider_status"] == "unavailable"
    assert degraded_resp.json()["model_available"] is False
    assert degraded_resp.json()["memory"] == "connected"


def test_create_session_explicitly_and_implicitly(
    client_bundle: tuple[TestClient, FakeModelRouter, ConversationManager],
) -> None:
    client, router, manager = client_bundle

    # Explicit creation via POST /api/v1/sessions
    created_resp = client.post("/api/v1/sessions")
    assert created_resp.status_code == 201
    created_body = created_resp.json()
    assert created_body["status"] == "created"
    assert manager.has_session(created_body["session_id"]) is True

    # Implicit creation on first POST /api/v1/chat without session_id
    chat_resp = client.post("/api/v1/chat", json={"message": "Привет"})
    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert chat_body["session_id"]
    assert chat_body["session_id"] != created_body["session_id"]
    assert chat_body["assistant"] == "LEON"
    assert chat_body["message"] == "echo:Привет"
    assert chat_body["model"] == "qwen3:8b"
    assert chat_body["provider"] == "ollama"
    assert chat_body["status"] == "success"
    assert manager.has_session(chat_body["session_id"]) is True
    assert len(router.calls) == 1


def test_chat_continues_dialog_and_passes_full_history(
    client_bundle: tuple[TestClient, FakeModelRouter, ConversationManager],
) -> None:
    client, router, manager = client_bundle

    r1 = client.post("/api/v1/chat", json={"message": "Привет", "language": "ru"})
    assert r1.status_code == 200
    session_id = r1.json()["session_id"]
    assert manager.get_session(session_id).language == "ru"

    assert router.calls[0] == [
        {"role": "system", "content": LEON_SYSTEM_PROMPT},
        {"role": "user", "content": "Привет"},
    ]

    r2 = client.post(
        "/api/v1/chat",
        json={"message": "Второй вопрос", "session_id": session_id},
    )
    assert r2.status_code == 200
    assert r2.json()["session_id"] == session_id
    assert router.calls[1] == [
        {"role": "system", "content": LEON_SYSTEM_PROMPT},
        {"role": "user", "content": "Привет"},
        {"role": "assistant", "content": "echo:Привет"},
        {"role": "user", "content": "Второй вопрос"},
    ]
    assert len(manager.get_messages(session_id)) == 5


def test_delete_session_and_reject_further_use(
    client_bundle: tuple[TestClient, FakeModelRouter, ConversationManager],
) -> None:
    client, router, manager = client_bundle

    r1 = client.post("/api/v1/chat", json={"message": "Начнём"})
    assert r1.status_code == 200
    session_id = r1.json()["session_id"]

    del_resp = client.delete(f"/api/v1/sessions/{session_id}")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"session_id": session_id, "status": "deleted"}
    assert manager.has_session(session_id) is False

    # Deleting again returns 404.
    assert client.delete(f"/api/v1/sessions/{session_id}").status_code == 404

    # Continuing a deleted session must return 404 and not silently recreate it.
    after_delete = client.post(
        "/api/v1/chat",
        json={"message": "Ты тут?", "session_id": session_id},
    )
    assert after_delete.status_code == 404
    assert after_delete.json() == {"detail": "Conversation session not found"}
    assert len(manager.sessions) == 0
    assert len(router.calls) == 1


def test_unknown_session_returns_404_without_creating_session(
    client_bundle: tuple[TestClient, FakeModelRouter, ConversationManager],
) -> None:
    client, router, manager = client_bundle

    resp = client.post(
        "/api/v1/chat",
        json={"message": "Hello", "session_id": "non-existent-session"},
    )
    assert resp.status_code == 404
    assert resp.json() == {"detail": "Conversation session not found"}
    assert len(manager.sessions) == 0
    assert router.calls == []

    # Whitespace-only session_id is rejected as validation error.
    blank_sid_resp = client.post(
        "/api/v1/chat",
        json={"message": "Hello", "session_id": "   "},
    )
    assert blank_sid_resp.status_code == 422
    assert len(manager.sessions) == 0
    assert router.calls == []


def test_empty_and_whitespace_messages_return_422(
    client_bundle: tuple[TestClient, FakeModelRouter, ConversationManager],
) -> None:
    client, router, manager = client_bundle

    empty_resp = client.post("/api/v1/chat", json={"message": ""})
    assert empty_resp.status_code == 422

    whitespace_resp = client.post("/api/v1/chat", json={"message": "   \n\t  "})
    assert whitespace_resp.status_code == 422

    assert len(manager.sessions) == 0
    assert router.calls == []


def test_language_validation_and_normalization(
    client_bundle: tuple[TestClient, FakeModelRouter, ConversationManager],
) -> None:
    client, router, manager = client_bundle

    valid_resp = client.post(
        "/api/v1/chat",
        json={"message": "Hi", "language": "EN-US"},
    )
    assert valid_resp.status_code == 200
    body = valid_resp.json()
    session_id = body["session_id"]
    assert manager.get_session(session_id).language == "en"
    assert body["language"] == "en"
    assert router.calls[0][0]["content"] == LEON_SYSTEM_PROMPT

    invalid_resp = client.post(
        "/api/v1/chat",
        json={"message": "Hi", "language": "invalid language!!"},
    )
    assert invalid_resp.status_code == 422


def test_model_error_returns_502_without_polluting_history_or_leaking_sessions(
    client_bundle: tuple[TestClient, FakeModelRouter, ConversationManager],
) -> None:
    client, router, manager = client_bundle
    router.fail_with = OllamaError("Ollama request timed out")

    # First request without session_id fails -> no orphan session leaked.
    first_fail = client.post("/api/v1/chat", json={"message": "Hello"})
    assert first_fail.status_code == 502
    assert "timed out" in first_fail.json()["detail"]
    assert len(manager.sessions) == 0

    # Existing session fails -> session stays intact, history is not polluted.
    session_id = manager.create_session()
    second_fail = client.post(
        "/api/v1/chat",
        json={"message": "Hello again", "session_id": session_id},
    )
    assert second_fail.status_code == 502
    assert manager.has_session(session_id) is True
    assert len(manager.get_messages(session_id)) == 1


def test_unexpected_model_error_returns_500(
    client_bundle: tuple[TestClient, FakeModelRouter, ConversationManager],
) -> None:
    client, router, manager = client_bundle
    router.fail_with = RuntimeError("unexpected crash")

    resp = client.post("/api/v1/chat", json={"message": "Hello"})
    assert resp.status_code == 500
    assert resp.json() == {"detail": "Internal server error"}
    assert len(manager.sessions) == 0


def test_router_error_status_mappings(
    client_bundle: tuple[TestClient, FakeModelRouter, ConversationManager],
) -> None:
    client, router, manager = client_bundle

    router.fail_with = ProviderNotFoundError("Unknown AI provider: 'nope'")
    resp_unknown = client.post(
        "/api/v1/chat",
        json={"message": "Hello", "provider": "nope"},
    )
    assert resp_unknown.status_code == 400
    assert "Unknown AI provider" in resp_unknown.json()["detail"]

    router.fail_with = ProviderDisabledError("AI provider 'openai' is disabled")
    resp_disabled = client.post(
        "/api/v1/chat",
        json={"message": "Hello", "provider": "openai"},
    )
    assert resp_disabled.status_code == 400

    router.fail_with = ProviderTimeoutError("Provider timed out")
    resp_timeout = client.post("/api/v1/chat", json={"message": "Hello"})
    assert resp_timeout.status_code == 504
    assert len(manager.sessions) == 0


def test_memory_storage_error_returns_503() -> None:
    class BrokenConversationManager:
        def create_session(self, *, language: str | None = None) -> str:
            raise MemoryStorageError("disk unavailable")

        def get_or_create_session(
            self,
            session_id: str | None = None,
            *,
            language: str | None = None,
        ) -> str:
            raise MemoryStorageError("disk unavailable")

        def delete_session(self, session_id: str) -> bool:
            raise MemoryStorageError("disk unavailable")

    settings = Settings(
        app_name="LEON",
        env="test",
        ollama_model="qwen3:8b",
        memory_db_path=":memory:",
    )
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_model_router] = lambda: FakeModelRouter()
    app.dependency_overrides[get_memory_service] = lambda: FakeMemoryService(healthy=False)
    app.dependency_overrides[get_conversation_manager] = lambda: BrokenConversationManager()

    try:
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["memory"] == "unavailable"

            assert client.post("/api/v1/sessions").status_code == 503
            assert client.post("/api/v1/chat", json={"message": "Hi"}).status_code == 503
            assert client.delete("/api/v1/sessions/any").status_code == 503
    finally:
        app.dependency_overrides.clear()

