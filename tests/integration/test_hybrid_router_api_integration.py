import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest

from core.conversation.manager import LEON_SYSTEM_PROMPT
from core.model_router.config import ModelRouterConfig, ProviderConfig
from core.model_router.ollama_client import OllamaClient
from core.model_router.providers import OllamaProvider, OpenAICompatibleProvider
from core.model_router.router import ModelRouter
from core.model_router.types import RouteTarget
from core.orchestrator.main import app, get_model_router


def test_conversation_api_with_hybrid_router_model_switch_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "hybrid_api.db"))
    monkeypatch.setenv("MOCK_BACKUP_API_KEY", "mock-secret-key-for-test")

    ollama_calls: list[dict] = []
    fail_ollama = {"mode": None}

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.26"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "qwen3:8b", "model": "qwen3:8b"},
                        {"name": "qwen3:4b", "model": "qwen3:4b"},
                    ]
                },
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            ollama_calls.append(body)
            if fail_ollama["mode"] == "timeout":
                raise httpx.ReadTimeout("simulated timeout")
            if fail_ollama["mode"] == "unavailable":
                return httpx.Response(
                    404,
                    json={"error": f"model '{body['model']}' not found"},
                )
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {
                        "role": "assistant",
                        "content": f"ollama[{body['model']}]:{body['messages'][-1]['content']}",
                    },
                    "done": True,
                    "done_reason": "stop",
                },
            )
        return httpx.Response(404)

    def backup_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"backup[{body['model']}]:{body['messages'][-1]['content']}",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    ollama_http = httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(ollama_handler),
    )
    backup_http = httpx.AsyncClient(
        base_url="https://backup.example.invalid/v1",
        transport=httpx.MockTransport(backup_handler),
    )

    ollama_cfg = ProviderConfig(
        name="ollama",
        kind="ollama",
        enabled=True,
        is_local=True,
        base_url="http://127.0.0.1:11434",
        default_model="qwen3:8b",
        models=("qwen3:8b", "qwen3:4b"),
        timeout=30.0,
        max_concurrent_requests=1,
    )
    backup_cfg = ProviderConfig(
        name="backup_cloud",
        kind="openai_compatible",
        enabled=True,
        is_local=False,
        base_url="https://backup.example.invalid/v1",
        default_model="backup-mini",
        models=("backup-mini",),
        timeout=30.0,
        api_key_env="MOCK_BACKUP_API_KEY",
    )
    disabled_cfg = ProviderConfig(
        name="disabled_cloud",
        kind="openai_compatible",
        enabled=False,
        is_local=False,
        base_url="https://disabled.example.invalid/v1",
        default_model="disabled-model",
        api_key_env="UNUSED_KEY",
    )

    router_config = ModelRouterConfig(
        default_provider="ollama",
        default_model="qwen3:8b",
        providers={
            "ollama": ollama_cfg,
            "backup_cloud": backup_cfg,
            "disabled_cloud": disabled_cfg,
        },
        fallback_chain=(RouteTarget(provider="backup_cloud", model="backup-mini"),),
    )

    router = ModelRouter(
        config=router_config,
        providers={
            "ollama": OllamaProvider(
                client=OllamaClient(
                    base_url="http://127.0.0.1:11434",
                    model="qwen3:8b",
                    timeout=30.0,
                    client=ollama_http,
                ),
                config=ollama_cfg,
            ),
            "backup_cloud": OpenAICompatibleProvider(
                backup_cfg,
                client=backup_http,
            ),
            "disabled_cloud": OpenAICompatibleProvider(disabled_cfg),
        },
    )

    app.dependency_overrides[get_model_router] = lambda: router
    try:
        with TestClient(app) as client:
            # 1. Provider-agnostic /health & /api/v1/models
            health = client.get("/health")
            assert health.status_code == 200
            h = health.json()
            assert h["provider"] == "ollama"
            assert h["provider_status"] == "connected"
            assert h["model"] == "qwen3:8b"
            assert h["model_available"] is True
            assert h["providers"]["disabled_cloud"]["enabled"] is False

            models_resp = client.get("/api/v1/models")
            assert models_resp.status_code == 200
            assert models_resp.json()["active_provider"] == "ollama"
            assert models_resp.json()["active_model"] == "qwen3:8b"

            # 2. Normal Qwen 3 8B turn creates session
            r1 = client.post("/api/v1/chat", json={"message": "Привет, LEON"})
            assert r1.status_code == 200
            body1 = r1.json()
            session_id = body1["session_id"]
            assert body1["provider"] == "ollama"
            assert body1["model"] == "qwen3:8b"
            assert body1["message"] == "ollama[qwen3:8b]:Привет, LEON"

            # 3. Model switch inside same session preserves full history
            r2 = client.post(
                "/api/v1/chat",
                json={
                    "message": "Второй вопрос",
                    "session_id": session_id,
                    "model": "qwen3:4b",
                },
            )
            assert r2.status_code == 200
            assert r2.json()["model"] == "qwen3:4b"
            assert LEON_SYSTEM_PROMPT in ollama_calls[1]["messages"][0]["content"]
            assert "Russian (Русский, code: ru)" in ollama_calls[1]["messages"][0]["content"]
            assert ollama_calls[1]["messages"][1:] == [
                {"role": "user", "content": "Привет, LEON"},
                {"role": "assistant", "content": "ollama[qwen3:8b]:Привет, LEON"},
                {"role": "user", "content": "Второй вопрос"},
            ]

            # 4. Primary Ollama times out -> transparent fallback to backup_cloud
            fail_ollama["mode"] = "timeout"
            r3 = client.post(
                "/api/v1/chat",
                json={"message": "Третий вопрос", "session_id": session_id},
            )
            assert r3.status_code == 200
            body3 = r3.json()
            assert body3["provider"] == "backup_cloud"
            assert body3["model"] == "backup-mini"
            assert body3["message"] == "backup[backup-mini]:Третий вопрос"

            # 5. Unknown provider and disabled provider return HTTP 400
            assert (
                client.post(
                    "/api/v1/chat",
                    json={"message": "test", "provider": "nonexistent"},
                ).status_code
                == 400
            )
            assert (
                client.post(
                    "/api/v1/chat",
                    json={"message": "test", "provider": "disabled_cloud"},
                ).status_code
                == 400
            )
    finally:
        app.dependency_overrides.clear()
