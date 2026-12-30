from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from core.conversation.manager import LEON_SYSTEM_PROMPT
from core.model_router.router import ModelResponse
from core.orchestrator.main import app, get_model_router
from modules.memory import MemoryStorageError, SQLiteMemoryRepository


class PersistentStubModelRouter:
    def __init__(self) -> None:
        self.received_histories: list[list[dict[str, str]]] = []

    async def generate(self, messages: list[dict[str, str]]) -> ModelResponse:
        self.received_histories.append([dict(item) for item in messages])
        user_messages = [m["content"] for m in messages if m["role"] == "user"]
        return ModelResponse(
            model="stub-qwen",
            provider="stub",
            content=f"seen={len(user_messages)}:{user_messages[-1]}",
        )

    async def health(self) -> bool:
        return True

    async def model_available(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


def test_conversation_history_and_sessions_survive_full_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "restart_test.db"
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(db_file))
    monkeypatch.setenv("LEON_MAX_MESSAGES", "10")

    router_run1 = PersistentStubModelRouter()
    app.dependency_overrides[get_model_router] = lambda: router_run1
    try:
        # Process Run #1: create two sessions and exchange messages.
        with TestClient(app) as client1:
            health = client1.get("/health")
            assert health.status_code == 200
            assert health.json()["memory"] == "connected"

            r1 = client1.post(
                "/api/v1/chat",
                json={"message": "Привет, запомни тему проекта", "language": "ru"},
            )
            assert r1.status_code == 200
            session_a = r1.json()["session_id"]

            r2 = client1.post(
                "/api/v1/chat",
                json={"message": "Второе сообщение в A", "session_id": session_a},
            )
            assert r2.status_code == 200
            assert r2.json()["session_id"] == session_a

            r_b = client1.post(
                "/api/v1/chat",
                json={"message": "Изолированная сессия B", "language": "en"},
            )
            assert r_b.status_code == 200
            session_b = r_b.json()["session_id"]
            assert session_b != session_a
    finally:
        app.dependency_overrides.clear()

    assert db_file.exists()

    # Process Run #2 (simulated full restart with fresh state & router, same SQLite DB).
    router_run2 = PersistentStubModelRouter()
    app.dependency_overrides[get_model_router] = lambda: router_run2
    try:
        with TestClient(app) as client2:
            # Continue session_a after restart -> full history from Run #1 is restored.
            r3 = client2.post(
                "/api/v1/chat",
                json={"message": "Третье сообщение после рестарта", "session_id": session_a},
            )
            assert r3.status_code == 200
            assert r3.json()["session_id"] == session_a
            assert r3.json()["message"] == "seen=3:Третье сообщение после рестарта"

            assert router_run2.received_histories[0] == [
                {"role": "system", "content": LEON_SYSTEM_PROMPT},
                {"role": "user", "content": "Привет, запомни тему проекта"},
                {"role": "assistant", "content": "seen=1:Привет, запомни тему проекта"},
                {"role": "user", "content": "Второе сообщение в A"},
                {"role": "assistant", "content": "seen=2:Второе сообщение в A"},
                {"role": "user", "content": "Третье сообщение после рестарта"},
            ]

            # Session B remained strictly isolated from Session A after restart.
            r_b2 = client2.post(
                "/api/v1/chat",
                json={"message": "Follow-up in B", "session_id": session_b},
            )
            assert r_b2.status_code == 200
            assert router_run2.received_histories[1] == [
                {"role": "system", "content": LEON_SYSTEM_PROMPT},
                {"role": "user", "content": "Изолированная сессия B"},
                {"role": "assistant", "content": "seen=1:Изолированная сессия B"},
                {"role": "user", "content": "Follow-up in B"},
            ]

            # Delete session_a and verify deletion persists across another restart.
            del_resp = client2.delete(f"/api/v1/sessions/{session_a}")
            assert del_resp.status_code == 200
    finally:
        app.dependency_overrides.clear()

    # Process Run #3: session_a stays deleted (404), session_b still exists.
    router_run3 = PersistentStubModelRouter()
    app.dependency_overrides[get_model_router] = lambda: router_run3
    try:
        with TestClient(app) as client3:
            missing_a = client3.post(
                "/api/v1/chat",
                json={"message": "После удаления", "session_id": session_a},
            )
            assert missing_a.status_code == 404

            still_b = client3.post(
                "/api/v1/chat",
                json={"message": "Still alive", "session_id": session_b},
            )
            assert still_b.status_code == 200
            assert still_b.json()["message"] == "seen=3:Still alive"
    finally:
        app.dependency_overrides.clear()

    # Verify DB does not auto-save ordinary chat messages into long-term memory.
    repo = SQLiteMemoryRepository(db_file)
    repo.initialize()
    try:
        assert repo.list_memories() == []
    finally:
        repo.close()


def test_corrupted_database_blocks_startup_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corrupted_db = tmp_path / "broken.db"
    corrupted_db.write_bytes(b"corrupted-data-not-sqlite" * 32)
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(corrupted_db))

    with pytest.raises(MemoryStorageError):
        with TestClient(app):
            pass
