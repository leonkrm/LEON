import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest

from core.conversation.manager import LEON_SYSTEM_PROMPT
from core.model_router.config import ModelRouterConfig, ProviderConfig
from core.model_router.ollama_client import OllamaClient
from core.model_router.providers import OllamaProvider
from core.model_router.router import ModelRouter
from core.orchestrator.main import app, get_model_router


def _make_mock_router() -> tuple[ModelRouter, list[dict]]:
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.26"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen3:8b", "model": "qwen3:8b"}]},
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            captured_payloads.append(body)
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {
                        "role": "assistant",
                        "content": f"reply#{len(captured_payloads)}",
                    },
                    "done": True,
                    "done_reason": "stop",
                },
            )
        return httpx.Response(404)

    http_client = httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    )
    cfg = ProviderConfig(
        name="ollama",
        kind="ollama",
        enabled=True,
        is_local=True,
        base_url="http://127.0.0.1:11434",
        default_model="qwen3:8b",
        models=("qwen3:8b",),
        timeout=30.0,
        max_concurrent_requests=1,
    )
    router = ModelRouter(
        config=ModelRouterConfig(
            default_provider="ollama",
            default_model="qwen3:8b",
            providers={"ollama": cfg},
        ),
        providers={
            "ollama": OllamaProvider(
                client=OllamaClient(
                    base_url="http://127.0.0.1:11434",
                    model="qwen3:8b",
                    timeout=30.0,
                    client=http_client,
                ),
                config=cfg,
            )
        },
    )
    return router, captured_payloads


def test_multilingual_auto_switching_short_messages_and_context_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "multilingual.db"))
    router, payloads = _make_mock_router()
    app.dependency_overrides[get_model_router] = lambda: router

    try:
        with TestClient(app) as client:
            # Inspect /api/v1/languages
            langs_resp = client.get("/api/v1/languages")
            assert langs_resp.status_code == 200
            supported_codes = [item["code"] for item in langs_resp.json()["supported"]]
            planned_codes = [item["code"] for item in langs_resp.json()["planned"]]
            assert supported_codes == ["ru", "kk", "en", "ko", "zh"]
            assert "uz" in planned_codes

            # Turn 1: Russian
            r1 = client.post(
                "/api/v1/chat",
                json={"message": "Привет, меня зовут Леон, я строю AI платформу."},
            )
            assert r1.status_code == 200
            b1 = r1.json()
            sid = b1["session_id"]
            assert b1["language"] == "ru"
            assert b1["detected_language"] == "ru"
            assert "Russian (Русский, code: ru)" in payloads[0]["messages"][0]["content"]

            # Turn 2: Very short ambiguous message ("ok") keeps Russian context!
            r2 = client.post(
                "/api/v1/chat",
                json={"message": "ok", "session_id": sid},
            )
            assert r2.status_code == 200
            b2 = r2.json()
            assert b2["language"] == "ru"
            assert b2["detected_language"] is None
            assert b2["language_source"] == "session_context"

            # Turn 3: Switch to Kazakh in auto mode — preserves full history!
            r3 = client.post(
                "/api/v1/chat",
                json={"message": "Сәлем, менің атым кім?", "session_id": sid},
            )
            assert r3.status_code == 200
            assert r3.json()["language"] == "kk"
            assert "Kazakh (Қазақша, code: kk)" in payloads[2]["messages"][0]["content"]
            assert payloads[2]["messages"][1]["content"].startswith("Привет, меня зовут Леон")

            # Turn 4: Switch to Korean
            r4 = client.post(
                "/api/v1/chat",
                json={"message": "안녕하세요, 제가 무엇을 만들고 있는지 기억해요?", "session_id": sid},
            )
            assert r4.status_code == 200
            assert r4.json()["language"] == "ko"
            assert "Korean (한국어, code: ko)" in payloads[3]["messages"][0]["content"]

            # Turn 5: Switch to Chinese (mixed with English technical term)
            r5 = client.post(
                "/api/v1/chat",
                json={"message": "你好，请帮我 review 这个 FastAPI 项目。", "session_id": sid},
            )
            assert r5.status_code == 200
            assert r5.json()["language"] == "zh"
            sys_prompt_5 = payloads[4]["messages"][0]["content"]
            assert "Chinese (中文, code: zh)" in sys_prompt_5
            assert "mixes multiple languages" in sys_prompt_5

            # Turn 6: Switch to English — all earlier turns remain in context
            r6 = client.post(
                "/api/v1/chat",
                json={"message": "Summarize our conversation so far.", "session_id": sid},
            )
            assert r6.status_code == 200
            assert r6.json()["language"] == "en"
            assert "English (English, code: en)" in payloads[5]["messages"][0]["content"]
            assert len(payloads[5]["messages"]) == 12  # system + 5*(user+assistant) + user6
            assert LEON_SYSTEM_PROMPT in payloads[5]["messages"][0]["content"]
    finally:
        app.dependency_overrides.clear()


def test_explicit_language_lock_not_overwritten_and_persists_across_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "locked_lang.db"
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(db_file))

    router1, payloads1 = _make_mock_router()
    app.dependency_overrides[get_model_router] = lambda: router1
    try:
        with TestClient(app) as client1:
            # Explicitly create session pinned to Kazakh ('kz' alias -> 'kk')
            created = client1.post("/api/v1/sessions", json={"language": "kz"})
            assert created.status_code == 201
            sid = created.json()["session_id"]
            assert created.json()["language"] == "kk"

            # User writes in English, but session stays strictly locked to Kazakh!
            r1 = client1.post(
                "/api/v1/chat",
                json={"message": "Hello, explain FastAPI routing.", "session_id": sid},
            )
            assert r1.status_code == 200
            b1 = r1.json()
            assert b1["detected_language"] == "en"
            assert b1["language"] == "kk"
            assert b1["language_source"] == "session_preference"
            assert "Kazakh (Қазақша, code: kk)" in payloads1[0]["messages"][0]["content"]

            # Session language preference was NOT overwritten by the English message.
            sess_lang = client1.get(f"/api/v1/sessions/{sid}/language")
            assert sess_lang.status_code == 200
            assert sess_lang.json()["language"] == "kk"
            assert sess_lang.json()["locked"] is True

            # Set global user preference to Korean.
            pref_resp = client1.put(
                "/api/v1/preferences/language",
                json={"language": "ko"},
            )
            assert pref_resp.status_code == 200
            assert pref_resp.json() == {"language": "ko", "locked": True}

            # Planned Uzbek ('uz') returns 422 clearly.
            uz_resp = client1.put(
                "/api/v1/preferences/language",
                json={"language": "uz"},
            )
            assert uz_resp.status_code == 422
    finally:
        app.dependency_overrides.clear()

    # Simulated restart: both session lock ('kk') and user preference ('ko') persist.
    router2, payloads2 = _make_mock_router()
    app.dependency_overrides[get_model_router] = lambda: router2
    try:
        with TestClient(app) as client2:
            # Session 'sid' is STILL locked to 'kk' even when user writes Russian.
            r2 = client2.post(
                "/api/v1/chat",
                json={"message": "Расскажи дальше на эту тему.", "session_id": sid},
            )
            assert r2.status_code == 200
            assert r2.json()["detected_language"] == "ru"
            assert r2.json()["language"] == "kk"
            assert len(payloads2[0]["messages"]) == 4  # system + u1 + a1 + u2

            # Manual switch of session language to 'ru' preserves full context!
            sw = client2.put(
                f"/api/v1/sessions/{sid}/language",
                json={"language": "ru"},
            )
            assert sw.status_code == 200
            assert sw.json()["language"] == "ru"

            r3 = client2.post(
                "/api/v1/chat",
                json={"message": "Continue in Russian please.", "session_id": sid},
            )
            assert r3.status_code == 200
            assert r3.json()["language"] == "ru"
            assert len(payloads2[1]["messages"]) == 6

            # New session without explicit language inherits persisted global user preference 'ko'.
            r_new = client2.post(
                "/api/v1/chat",
                json={"message": "Hello from a brand new session!"},
            )
            assert r_new.status_code == 200
            assert r_new.json()["detected_language"] == "en"
            assert r_new.json()["language"] == "ko"
            assert r_new.json()["language_source"] == "user_preference"
    finally:
        app.dependency_overrides.clear()
