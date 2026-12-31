import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import base64
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from apps.desktop.api_client import LeonAPIClient
from apps.desktop.main import create_application
from apps.desktop.main_window import LeonMainWindow
from apps.desktop.settings_store import DesktopSettingsStore
from core.language import LanguageService, load_language_registry
from core.model_router.config import ModelRouterConfig, ProviderConfig
from core.model_router.ollama_client import OllamaClient
from core.model_router.providers import OllamaProvider
from core.model_router.router import ModelRouter
from core.orchestrator.main import (
    app,
    get_model_router,
    get_voice_session_manager,
)
from modules.speech import (
    CoreReply,
    EspeakNGTTSEngine,
    SpeechLanguageBridge,
    VoiceSessionManager,
)
from tests.unit.test_knowledge_loaders_and_chunker import build_pdf_bytes
from tests.unit.test_voice_session_manager import (
    FakeAudioInput,
    FakeAudioOutput,
    FakeSTTEngine,
)


@pytest.fixture(scope="module")
def qt_app():
    return create_application([])


def _build_controllable_router(
    state: dict[str, Any],
    recorded_calls: list[dict[str, Any]],
) -> ModelRouter:
    def handler(request: httpx.Request) -> httpx.Response:
        if state.get("offline"):
            raise httpx.ConnectError("Ollama service unavailable")
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.26"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen3:8b", "model": "qwen3:8b"}]},
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            recorded_calls.append(body)
            last_user = body["messages"][-1]["content"]
            if "Phobos" in last_user or "Mars" in last_user or "orbit" in last_user:
                content = (
                    "According to the indexed handbook, Mars has two moons: "
                    "Phobos and Deimos [1]."
                )
            elif "What system" in last_user or "navigation" in last_user.lower():
                content = (
                    "In English: based on our earlier Russian conversation, "
                    "we are building a navigation system."
                )
            else:
                content = f"LEON reply: {last_user}"
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": content},
                    "done": True,
                },
            )
        return httpx.Response(404)

    ollama_cfg = ProviderConfig(
        name="ollama",
        kind="ollama",
        enabled=True,
        is_local=True,
        base_url="http://127.0.0.1:11434",
        default_model="qwen3:8b",
        models=("qwen3:8b",),
    )
    provider = OllamaProvider(
        client=OllamaClient(
            base_url="http://127.0.0.1:11434",
            model="qwen3:8b",
            client=httpx.AsyncClient(
                base_url="http://127.0.0.1:11434",
                transport=httpx.MockTransport(handler),
            ),
        ),
        config=ollama_cfg,
    )
    return ModelRouter(
        providers={"ollama": provider},
        config=ModelRouterConfig(
            default_provider="ollama",
            default_model="qwen3:8b",
            providers={"ollama": ollama_cfg},
        ),
    )


def test_scenario_1_desktop_conversation_survives_full_app_and_core_restart(
    qt_app,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 1: Open LEON, chat, close app & core, reopen -> history is available."""
    mem_db = tmp_path / "s1_memory.db"
    kb_db = tmp_path / "s1_knowledge.db"
    settings_path = tmp_path / "s1_desktop.json"
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(mem_db))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(kb_db))

    calls: list[dict[str, Any]] = []
    router1 = _build_controllable_router({"offline": False}, calls)
    app.dependency_overrides[get_model_router] = lambda: router1
    try:
        with TestClient(app) as client1:
            win1 = LeonMainWindow(
                api_client=LeonAPIClient(base_url="http://testserver", client=client1),
                settings_store=DesktopSettingsStore(settings_path),
            )
            win1.show()
            win1.navigate_to("chat", animate=False)
            assert win1.wait_for_tasks() is True
            win1.chat_view.message_input.setText("First message before full restart")
            win1.chat_view.send_btn.click()
            assert win1.wait_for_tasks() is True
            sid = win1.chat_view.current_session_id
            assert sid is not None
            win1.close()
    finally:
        app.dependency_overrides.clear()

    # Reopen both LEON Core (new lifespan on same SQLite DB) and LEON Desktop
    router2 = _build_controllable_router({"offline": False}, calls)
    app.dependency_overrides[get_model_router] = lambda: router2
    try:
        with TestClient(app) as client2:
            win2 = LeonMainWindow(
                api_client=LeonAPIClient(base_url="http://testserver", client=client2),
                settings_store=DesktopSettingsStore(settings_path),
            )
            win2.show()
            try:
                win2.navigate_to("chat", animate=False)
                assert win2.wait_for_tasks() is True
                assert win2.chat_view.current_session_id == sid
                transcript = win2.chat_view.transcript_view.toPlainText()
                assert "First message before full restart" in transcript
            finally:
                win2.close()
    finally:
        app.dependency_overrides.clear()


def test_scenario_2_switch_language_russian_to_english_preserves_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 2: Switch language ru -> en while preserving conversation context."""
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "s2_memory.db"))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "s2_knowledge.db"))

    calls: list[dict[str, Any]] = []
    router = _build_controllable_router({"offline": False}, calls)
    app.dependency_overrides[get_model_router] = lambda: router
    try:
        with TestClient(app) as client:
            r1 = client.post(
                "/api/v1/chat",
                json={
                    "message": "Привет, мы разрабатываем систему навигации Альтаир.",
                    "language": "auto",
                },
            )
            assert r1.status_code == 200
            body1 = r1.json()
            sid = body1["session_id"]
            assert body1["language"] == "ru"

            # Explicitly switch session language to English
            switch = client.put(
                f"/api/v1/sessions/{sid}/language",
                json={"language": "en"},
            )
            assert switch.status_code == 200
            assert switch.json()["language"] == "en"

            r2 = client.post(
                "/api/v1/chat",
                json={
                    "session_id": sid,
                    "message": "What system are we building?",
                    "language": "auto",
                },
            )
            assert r2.status_code == 200
            body2 = r2.json()
            assert body2["language"] == "en"

            # Verify prior Russian turn & English instruction both reached the model
            second_call = calls[-1]["messages"]
            assert any("Альтаир" in m["content"] for m in second_call)
            assert any(
                "English" in m["content"]
                for m in second_call
                if m["role"] == "system"
            )
    finally:
        app.dependency_overrides.clear()


def test_scenario_3_and_4_pdf_book_qa_with_sources_and_research_agent(
    qt_app,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenarios 3 & 4: Upload PDF book -> Q&A with sources -> Research Agent queries KB."""
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "s34_memory.db"))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "s34_knowledge.db"))

    book_pdf = tmp_path / "mars_exploration.pdf"
    book_pdf.write_bytes(
        build_pdf_bytes(
            [
                "Chapter 1: Orbital insertion around Mars requires precise aero-braking.",
                "Chapter 2: Mars has two moons named Phobos and Deimos with low gravity.",
            ],
            title="Mars Exploration Handbook",
        )
    )
    notes_md = tmp_path / "rover_notes.md"
    notes_md.write_text(
        "# Mars Rover Notes\nPhobos completes an orbit around Mars in under 8 hours.\n",
        encoding="utf-8",
    )

    calls: list[dict[str, Any]] = []
    router = _build_controllable_router({"offline": False}, calls)
    app.dependency_overrides[get_model_router] = lambda: router
    try:
        with TestClient(app) as client:
            win = LeonMainWindow(
                api_client=LeonAPIClient(base_url="http://testserver", client=client),
                settings_store=DesktopSettingsStore(tmp_path / "s34_desktop.json"),
            )
            win.show()
            try:
                # Scenario 3: Upload PDF via Desktop KnowledgeView & get grounded answer + sources
                win.navigate_to("knowledge", animate=False)
                assert win.wait_for_tasks() is True
                win.knowledge_view.file_path_input.setText(str(book_pdf))
                win.knowledge_view.upload_btn.click()
                assert win.wait_for_tasks() is True
                assert win.knowledge_view.docs_list.count() == 1

                win.knowledge_view.query_input.setText("What are the two moons of Mars?")
                win.knowledge_view.ask_btn.click()
                assert win.wait_for_tasks() is True
                assert "Phobos" in win.knowledge_view.answer_view.toPlainText()
                assert win.knowledge_view.sources_list.count() >= 1
                assert "mars_exploration.pdf" in win.knowledge_view.sources_list.item(0).text()
                assert "Page 2" in win.knowledge_view.sources_list.item(0).text()

                # Index second source for multi-source Research Agent comparison
                win.knowledge_view.file_path_input.setText(str(notes_md))
                win.knowledge_view.upload_btn.click()
                assert win.wait_for_tasks() is True
                assert win.knowledge_view.docs_list.count() == 2

                # Scenario 4: Research Agent searches, compares & reports from local KB
                win.navigate_to("agents", animate=False)
                assert win.wait_for_tasks() is True
                res_state = win.agents_view.run_task(
                    "Research Phobos and Mars moons from local knowledge base",
                    agent_override="research",
                    steps=[
                        {
                            "tool_name": "knowledge_search",
                            "arguments": {"query": "Phobos Mars moons", "top_k": 5},
                        },
                        {
                            "tool_name": "knowledge_compare_sources",
                            "arguments": {"topic": "Phobos Mars moons"},
                        },
                        {
                            "tool_name": "research_generate_report",
                            "arguments": {
                                "topic": "Phobos Mars moons",
                            },
                        },
                    ],
                    wait=True,
                )
                assert res_state is not None
                assert res_state["status"] == "completed"
                assert "mars_exploration.pdf" in res_state["final_output"]
                assert "rover_notes.md" in res_state["final_output"]
            finally:
                win.close()
    finally:
        app.dependency_overrides.clear()


def test_scenario_5_coding_agent_analyzes_test_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 5: Coding Agent inspects a test project, detects a bug, and proposes a fix."""
    project_dir = tmp_path / "sample_project"
    project_dir.mkdir()
    (project_dir / "calculator.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (project_dir / "broken.py").write_text(
        "def broken_fn(:\n    return 1\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("LEON_AGENT_WORKSPACE", str(project_dir))
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "s5_memory.db"))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "s5_knowledge.db"))

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/agents/tasks",
            json={
                "goal": "Analyze test project structure, check syntax errors, and propose fixes",
                "agent_name": "coding",
                "steps": [
                    {"tool_name": "code_project_structure", "arguments": {"directory": "."}},
                    {"tool_name": "file_read", "arguments": {"path": "calculator.py"}},
                    {"tool_name": "code_syntax_check", "arguments": {"path": "."}},
                    {
                        "tool_name": "code_propose_fix",
                        "arguments": {
                            "path": "broken.py",
                            "issue_description": "SyntaxError in broken_fn signature",
                        },
                    },
                ],
            },
        )
        assert resp.status_code == 201
        state = resp.json()
        assert state["status"] == "completed"
        assert len(state["steps"]) == 4
        assert all(s["status"] == "completed" for s in state["steps"])
        assert "broken.py" in state["steps"][2]["output_text"]
        assert "invalid syntax" in state["steps"][2]["output_text"].lower()
        assert "broken.py" in state["final_output"]


def test_scenario_6_voice_request_and_real_voice_response(
    qt_app,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 6: User sends a voice request and gets a synthesized voice response."""
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "s6_memory.db"))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "s6_knowledge.db"))

    tts_engine = EspeakNGTTSEngine()
    if not tts_engine.is_available():
        pytest.skip("espeak-ng binary is not available")

    audio_out = FakeAudioOutput()

    async def responder(
        text: str,
        chat_session_id: str | None,
        response_language: str,
        language_instruction: str | None,
    ) -> CoreReply:
        return CoreReply(
            text=f"Привет, я Леон. Вы сказали: {text}",
            chat_session_id=chat_session_id or "voice-s6-chat",
            language=response_language,
        )

    voice_mgr = VoiceSessionManager(
        audio_input=FakeAudioInput(),
        stt_engine=FakeSTTEngine(
            transcript="Леон, какая сегодня задача?",
            detected_language="ru",
        ),
        tts_engine=tts_engine,
        audio_output=audio_out,
        core_responder=responder,
        language_bridge=SpeechLanguageBridge(
            LanguageService(registry=load_language_registry())
        ),
    )

    calls: list[dict[str, Any]] = []
    router = _build_controllable_router({"offline": False}, calls)
    app.dependency_overrides[get_model_router] = lambda: router
    app.dependency_overrides[get_voice_session_manager] = lambda: voice_mgr
    try:
        with TestClient(app) as client:
            win = LeonMainWindow(
                api_client=LeonAPIClient(base_url="http://testserver", client=client),
                settings_store=DesktopSettingsStore(tmp_path / "s6_desktop.json"),
            )
            win.show()
            try:
                win.navigate_to("chat", animate=False)
                assert win.wait_for_tasks() is True
                turn = win.chat_view.trigger_voice_listen(
                    duration_seconds=2.0,
                    wait=True,
                )
                assert turn is not None
                assert turn["response_language"] == "ru"
                assert turn["playback_completed"] is True
                assert audio_out.played_count == 1

                synth = win.chat_view.speak_last_reply(wait=True)
                assert synth is not None
                assert synth["engine"] == "espeak-ng"
                assert base64.b64decode(synth["audio_base64"]).startswith(b"RIFF")
            finally:
                win.close()
    finally:
        app.dependency_overrides.clear()


def test_scenario_7_ollama_outage_error_reporting_and_recovery(
    qt_app,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 7: Ollama goes unavailable -> LEON reports error -> recovers when Ollama returns."""
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "s7_memory.db"))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "s7_knowledge.db"))

    ollama_state = {"offline": False}
    calls: list[dict[str, Any]] = []
    router = _build_controllable_router(ollama_state, calls)
    app.dependency_overrides[get_model_router] = lambda: router

    try:
        with TestClient(app) as client:
            win = LeonMainWindow(
                api_client=LeonAPIClient(base_url="http://testserver", client=client),
                settings_store=DesktopSettingsStore(tmp_path / "s7_desktop.json"),
            )
            win.show()
            try:
                win.navigate_to("chat", animate=False)
                assert win.wait_for_tasks() is True

                # 1. Working turn before outage
                win.chat_view.message_input.setText("Message before outage")
                win.chat_view.send_btn.click()
                assert win.wait_for_tasks() is True
                sid = win.chat_view.current_session_id
                assert sid is not None
                assert win.error_banner.isVisible() is False

                # 2. Ollama becomes unavailable
                ollama_state["offline"] = True
                win.refresh_connection_status(wait=True)
                assert win.connection_pill.property("status") == "warn"
                assert "unavailable" in win.connection_pill.text()

                win.chat_view.message_input.setText("Message during outage")
                win.chat_view.send_btn.click()
                assert win.wait_for_tasks() is True
                assert win.error_banner.isVisible() is True
                assert client.get(f"/api/v1/sessions/{sid}/messages").json()["count"] == 2

                # 3. Ollama recovers -> status returns to ok and dialog continues cleanly
                ollama_state["offline"] = False
                win.refresh_connection_status(wait=True)
                assert win.connection_pill.property("status") == "ok"
                assert win.error_banner.isVisible() is False

                win.chat_view.message_input.setText("Message after recovery")
                win.chat_view.send_btn.click()
                assert win.wait_for_tasks() is True
                assert win.error_banner.isVisible() is False
                assert client.get(f"/api/v1/sessions/{sid}/messages").json()["count"] == 4
            finally:
                win.close()
    finally:
        app.dependency_overrides.clear()
