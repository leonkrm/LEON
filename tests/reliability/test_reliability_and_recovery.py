import asyncio
import json
from pathlib import Path
import stat

from fastapi.testclient import TestClient
import httpx
import pytest

from core.model_router.config import ModelRouterConfig, ProviderConfig
from core.model_router.ollama_client import OllamaClient
from core.model_router.providers import OllamaProvider, OpenAICompatibleProvider
from core.model_router.router import ModelRouter
from core.model_router.types import RouteTarget
from core.orchestrator.main import app, get_model_router
from core.reliability import (
    BackupIntegrityError,
    DatabaseBackupManager,
    check_database_integrity,
)


def _make_flaky_ollama_router(state: dict[str, str]) -> ModelRouter:
    def handler(request: httpx.Request) -> httpx.Response:
        if state["mode"] == "down":
            raise httpx.ConnectError("Ollama daemon restarting")
        if state["mode"] == "timeout":
            raise httpx.ReadTimeout("Long request timed out")
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.26"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen3:8b", "model": "qwen3:8b"}]},
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            if state["mode"] == "slow_ok":
                pass
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {
                        "role": "assistant",
                        "content": f"reply:{body['messages'][-1]['content']}",
                    },
                    "done": True,
                },
            )
        return httpx.Response(404)

    http_client = httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    )
    provider = OllamaProvider(
        client=OllamaClient(
            base_url="http://127.0.0.1:11434",
            model="qwen3:8b",
            client=http_client,
        )
    )
    return ModelRouter(providers={"ollama": provider})


def test_ollama_restart_connection_loss_and_long_timeout_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "rel_mem.db"))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "rel_kb.db"))

    state = {"mode": "ok"}
    router = _make_flaky_ollama_router(state)
    app.dependency_overrides[get_model_router] = lambda: router

    try:
        with TestClient(app) as client:
            # 1. Normal chat establishes session
            r1 = client.post("/api/v1/chat", json={"message": "Turn one"})
            assert r1.status_code == 200
            sid = r1.json()["session_id"]

            # 2. Ollama goes down (simulated restart / connection loss)
            state["mode"] = "down"
            health_down = client.get("/health")
            assert health_down.status_code == 200
            assert health_down.json()["provider_status"] == "unavailable"

            failed = client.post(
                "/api/v1/chat",
                json={"session_id": sid, "message": "During outage"},
            )
            assert failed.status_code == 502

            # History must not be corrupted by failed turn
            msgs_after_down = client.get(f"/api/v1/sessions/{sid}/messages").json()
            assert msgs_after_down["count"] == 2

            # 3. Long request timeout returns 504 cleanly without polluting history
            state["mode"] = "timeout"
            timed_out = client.post(
                "/api/v1/chat",
                json={"session_id": sid, "message": "Very slow query"},
            )
            assert timed_out.status_code == 504
            assert (
                client.get(f"/api/v1/sessions/{sid}/messages").json()["count"] == 2
            )

            # 4. Ollama comes back online -> same session continues seamlessly
            state["mode"] = "ok"
            assert client.get("/health").json()["provider_status"] == "connected"
            r2 = client.post(
                "/api/v1/chat",
                json={"session_id": sid, "message": "Back online"},
            )
            assert r2.status_code == 200
            assert r2.json()["session_id"] == sid
            assert (
                client.get(f"/api/v1/sessions/{sid}/messages").json()["count"] == 4
            )
    finally:
        app.dependency_overrides.clear()


def test_external_provider_failure_falls_back_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "fb_mem.db"))
    monkeypatch.setenv("TEST_FALLBACK_KEY", "mock-fallback-secret-123456")

    def primary_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "primary overloaded"})

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Recovered via fallback provider",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    ollama_cfg = ProviderConfig(
        name="ollama",
        kind="ollama",
        enabled=True,
        is_local=True,
        base_url="http://127.0.0.1:11434",
        default_model="qwen3:8b",
        models=("qwen3:8b",),
    )
    backup_cfg = ProviderConfig(
        name="backup",
        kind="openai_compatible",
        enabled=True,
        is_local=False,
        base_url="https://backup.example.invalid/v1",
        default_model="backup-small",
        models=("backup-small",),
        api_key_env="TEST_FALLBACK_KEY",
    )
    primary = OllamaProvider(
        client=OllamaClient(
            base_url="http://127.0.0.1:11434",
            model="qwen3:8b",
            client=httpx.AsyncClient(
                base_url="http://127.0.0.1:11434",
                transport=httpx.MockTransport(primary_handler),
            ),
        ),
        config=ollama_cfg,
    )
    fallback = OpenAICompatibleProvider(
        backup_cfg,
        client=httpx.AsyncClient(
            base_url="https://backup.example.invalid/v1",
            transport=httpx.MockTransport(fallback_handler),
        ),
    )

    router = ModelRouter(
        providers={"ollama": primary, "backup": fallback},
        config=ModelRouterConfig(
            default_provider="ollama",
            default_model="qwen3:8b",
            fallback_chain=(RouteTarget(provider="backup", model="backup-small"),),
            providers={
                "ollama": ollama_cfg,
                "backup": backup_cfg,
            },
        ),
    )

    app.dependency_overrides[get_model_router] = lambda: router
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/chat", json={"message": "Hello fallback"})
            assert resp.status_code == 200
            assert resp.json()["provider"] == "backup"
            assert "Recovered via fallback" in resp.json()["message"]
    finally:
        app.dependency_overrides.clear()


def test_backup_verify_tamper_rejection_and_corruption_recovery_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mem_db = tmp_path / "live_memory.db"
    kb_db = tmp_path / "live_knowledge.db"
    backup_dir = tmp_path / "backups"
    doc_file = tmp_path / "guide.txt"
    doc_file.write_text(
        "LEON recovery guide explains verified SQLite backups.",
        encoding="utf-8",
    )

    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(mem_db))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(kb_db))
    monkeypatch.setenv("LEON_BACKUP_DIR", str(backup_dir))

    router = _make_flaky_ollama_router({"mode": "ok"})
    app.dependency_overrides[get_model_router] = lambda: router

    try:
        with TestClient(app) as client:
            # 1. Populate memory & knowledge databases
            chat_resp = client.post(
                "/api/v1/chat",
                json={"message": "Critical user conversation to preserve"},
            )
            assert chat_resp.status_code == 200
            sid = chat_resp.json()["session_id"]

            mem_resp = client.post(
                "/api/v1/memory/entries",
                json={"content": "User lives in Almaty", "category": "fact"},
            )
            assert mem_resp.status_code == 201

            kb_resp = client.post(
                "/api/v1/knowledge/documents",
                json={"file_path": str(doc_file)},
            )
            assert kb_resp.status_code == 201

            # 2. Check integrity & create verified backup
            integrity = client.get("/api/v1/system/integrity")
            assert integrity.status_code == 200
            assert integrity.json()["healthy"] is True

            backup_resp = client.post(
                "/api/v1/system/backups",
                json={"label": "before_incident"},
            )
            assert backup_resp.status_code == 201
            backup_id = backup_resp.json()["backup_id"]
            assert len(backup_resp.json()["files"]) == 2

            # Backup DB file has restrictive 0600 permissions
            backed_mem = backup_dir / backup_id / "memory.db"
            mode = stat.S_IMODE(backed_mem.stat().st_mode)
            assert mode == 0o600

            verify_resp = client.post(f"/api/v1/system/backups/{backup_id}/verify")
            assert verify_resp.status_code == 200
            assert verify_resp.json()["valid"] is True

            # 3. Create a second backup and tamper with it -> verify & restore MUST fail
            tampered_id = client.post("/api/v1/system/backups").json()["backup_id"]
            (backup_dir / tampered_id / "memory.db").write_bytes(b"TAMPERED")
            assert (
                client.post(f"/api/v1/system/backups/{tampered_id}/verify").status_code
                == 422
            )
            assert (
                client.post(f"/api/v1/system/backups/{tampered_id}/restore").status_code
                == 422
            )

            # 4. Simulate catastrophic corruption of live memory DB
            app.state.memory_service.close()
            mem_db.write_bytes(b"CORRUPTED_DATABASE_BYTES_1234567890")
            assert check_database_integrity(mem_db).healthy is False

            # Integrity endpoint detects corruption; backup refuses to snapshot corrupted DB
            assert client.get("/api/v1/system/integrity").json()["healthy"] is False
            assert client.post("/api/v1/system/backups").status_code == 409

            # 5. Restore verified backup -> quarantines corrupted DB and restores all data!
            restored = client.post(f"/api/v1/system/backups/{backup_id}/restore")
            assert restored.status_code == 200
            assert restored.json()["status"] == "restored"
            assert "memory" in restored.json()["restored"]
            assert Path(restored.json()["quarantined"]["memory"]).exists()

            # 6. Live API & data fully recovered
            assert client.get("/api/v1/system/integrity").json()["healthy"] is True
            msgs = client.get(f"/api/v1/sessions/{sid}/messages")
            assert msgs.status_code == 200
            assert any(
                "Critical user conversation" in m["content"]
                for m in msgs.json()["messages"]
            )
            entries = client.get("/api/v1/memory/entries").json()["entries"]
            assert any("Almaty" in e["content"] for e in entries)
            assert client.get("/api/v1/knowledge/documents").json()["count"] == 1
    finally:
        app.dependency_overrides.clear()


def test_backup_manager_rejects_path_traversal_backup_id(tmp_path: Path) -> None:
    mgr = DatabaseBackupManager(tmp_path / "backups")
    with pytest.raises(Exception):
        mgr.verify_backup("../escape")


@pytest.mark.asyncio
async def test_concurrent_requests_same_session_and_multi_session_stability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "conc_mem.db"))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "conc_kb.db"))

    async def delayed_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            await asyncio.sleep(0.01)
            body = json.loads(request.content.decode())
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {
                        "role": "assistant",
                        "content": f"ok:{body['messages'][-1]['content']}",
                    },
                    "done": True,
                },
            )
        return httpx.Response(200, json={"version": "0.40.26"})

    provider = OllamaProvider(
        client=OllamaClient(
            base_url="http://127.0.0.1:11434",
            model="qwen3:8b",
            client=httpx.AsyncClient(
                base_url="http://127.0.0.1:11434",
                transport=httpx.MockTransport(delayed_handler),
            ),
        )
    )
    router = ModelRouter(providers={"ollama": provider})
    app.dependency_overrides[get_model_router] = lambda: router

    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
                base_url="http://testserver",
            ) as client:
                # Create one shared session
                created = await client.post("/api/v1/sessions", json={"language": "en"})
                assert created.status_code == 201
                shared_sid = created.json()["session_id"]

                # Fire 6 concurrent turns on the SAME session + 4 independent new sessions simultaneously
                same_session_tasks = [
                    client.post(
                        "/api/v1/chat",
                        json={"session_id": shared_sid, "message": f"Shared msg {i}"},
                    )
                    for i in range(6)
                ]
                separate_session_tasks = [
                    client.post(
                        "/api/v1/chat",
                        json={"message": f"Isolated msg {i}"},
                    )
                    for i in range(4)
                ]

                responses = await asyncio.gather(
                    *same_session_tasks,
                    *separate_session_tasks,
                )
                assert all(r.status_code == 200 for r in responses)

                # Shared session must have all 12 messages (6 user + 6 assistant), zero corruption/loss
                history = await client.get(f"/api/v1/sessions/{shared_sid}/messages")
                assert history.status_code == 200
                assert history.json()["count"] == 12
    finally:
        app.dependency_overrides.clear()
