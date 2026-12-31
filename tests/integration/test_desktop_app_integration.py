import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from collections.abc import Iterator
import json
from pathlib import Path
import threading
import time
from typing import Any

from fastapi.testclient import TestClient
import httpx
from PySide6.QtCore import QCoreApplication, QTimer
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


class DesktopTestEnv:
    def __init__(
        self,
        *,
        test_client: TestClient,
        api_client: LeonAPIClient,
        settings_store: DesktopSettingsStore,
        ollama_calls: list[dict[str, Any]],
        workspace: Path,
        tmp_path: Path,
    ) -> None:
        self.test_client = test_client
        self.api_client = api_client
        self.settings_store = settings_store
        self.ollama_calls = ollama_calls
        self.workspace = workspace
        self.tmp_path = tmp_path


@pytest.fixture
def desktop_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[DesktopTestEnv]:
    ws = tmp_path / "desktop_agent_ws"
    ws.mkdir()
    (ws / "readme.txt").write_text("LEON Desktop workspace probe.", encoding="utf-8")

    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "desktop_mem.db"))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "desktop_kb.db"))
    monkeypatch.setenv("LEON_AGENT_WORKSPACE", str(ws))

    ollama_calls: list[dict[str, Any]] = []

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
            last_msg = body["messages"][-1]["content"]
            if "Phobos" in last_msg or "Mars" in last_msg:
                reply_text = (
                    "According to the indexed handbook, Mars has two moons: "
                    "Phobos and Deimos [1]."
                )
            else:
                reply_text = f"LEON[{body['model']}]: {last_msg}"
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {
                        "role": "assistant",
                        "content": reply_text,
                    },
                    "done": True,
                    "done_reason": "stop",
                },
            )
        return httpx.Response(404)

    ollama_http = httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(ollama_handler),
    )
    ollama_provider = OllamaProvider(
        client=OllamaClient(
            base_url="http://127.0.0.1:11434",
            model="qwen3:8b",
            client=ollama_http,
        ),
    )
    router = ModelRouter(
        providers={"ollama": ollama_provider},
        config=ModelRouterConfig(
            default_provider="ollama",
            default_model="qwen3:8b",
            providers={
                "ollama": ProviderConfig(
                    name="ollama",
                    kind="ollama",
                    enabled=True,
                    is_local=True,
                    base_url="http://127.0.0.1:11434",
                    default_model="qwen3:8b",
                    models=("qwen3:8b", "qwen3:4b"),
                )
            },
        ),
    )

    tts_engine = EspeakNGTTSEngine()
    audio_output = FakeAudioOutput()

    async def voice_responder(
        text: str,
        chat_session_id: str | None,
        response_language: str,
        language_instruction: str | None,
    ) -> CoreReply:
        return CoreReply(
            text=f"Голосовой ответ LEON: {text}",
            chat_session_id=chat_session_id or "voice-chat-1",
            language=response_language,
        )

    voice_manager = VoiceSessionManager(
        audio_input=FakeAudioInput(),
        stt_engine=FakeSTTEngine(
            transcript="Привет Леон, как статус?",
            detected_language="ru",
        ),
        tts_engine=tts_engine,
        audio_output=audio_output,
        core_responder=voice_responder,
        language_bridge=SpeechLanguageBridge(
            LanguageService(registry=load_language_registry())
        ),
    )

    app.dependency_overrides[get_model_router] = lambda: router
    app.dependency_overrides[get_voice_session_manager] = lambda: voice_manager
    settings_store = DesktopSettingsStore(tmp_path / "desktop_settings.json")

    try:
        with TestClient(app) as client:
            api_client = LeonAPIClient(base_url="http://testserver", client=client)
            yield DesktopTestEnv(
                test_client=client,
                api_client=api_client,
                settings_store=settings_store,
                ollama_calls=ollama_calls,
                workspace=ws,
                tmp_path=tmp_path,
            )
    finally:
        app.dependency_overrides.clear()


def test_desktop_startup_connection_and_home_dashboard(
    qt_app,
    desktop_env: DesktopTestEnv,
) -> None:
    window = LeonMainWindow(
        api_client=desktop_env.api_client,
        settings_store=desktop_env.settings_store,
    )
    window.show()
    try:
        assert window.wait_for_tasks() is True
        assert window.windowTitle().startswith("LEON")
        assert window.current_page == "home"
        assert window.error_banner.isVisible() is False
        assert "qwen3:8b" in window.connection_pill.text()
        assert window.connection_pill.property("status") == "ok"

        assert window.home_view.model_card.value_label.text() == "qwen3:8b"
        assert "memories" in window.home_view.memory_card.value_label.text()
        assert "docs" in window.home_view.knowledge_card.value_label.text()
        assert "4 agents" in window.home_view.agent_card.value_label.text()
        assert "Pref: auto" in window.home_view.language_card.value_label.text()
        assert "espeak-ng" in window.home_view.speech_card.value_label.text()

        # Quick launch navigation works
        window.home_view.open_chat_btn.click()
        assert window.current_page == "chat"
        window.nav_buttons["knowledge"].click()
        assert window.current_page == "knowledge"
        window.nav_buttons["agents"].click()
        assert window.current_page == "agents"
        window.nav_buttons["memory"].click()
        assert window.current_page == "memory"
        window.nav_buttons["settings"].click()
        assert window.current_page == "settings"
        assert window.wait_for_tasks() is True
    finally:
        window.close()


def test_desktop_chat_sessions_history_language_and_delete(
    qt_app,
    desktop_env: DesktopTestEnv,
) -> None:
    window = LeonMainWindow(
        api_client=desktop_env.api_client,
        settings_store=desktop_env.settings_store,
    )
    try:
        window.navigate_to("chat", animate=False)
        assert window.wait_for_tasks() is True
        chat = window.chat_view

        # 1. Create a new session via button click
        chat.new_session_btn.click()
        assert window.wait_for_tasks() is True
        first_sid = chat.current_session_id
        assert first_sid is not None
        assert chat.session_list.count() == 1

        # 2. Send first message via composer + Send button
        chat.message_input.setText("Hello LEON, remember project Alpha.")
        chat.send_btn.click()
        assert window.wait_for_tasks() is True
        assert chat.current_session_id == first_sid
        assert "project Alpha" in chat.transcript_view.toPlainText()

        # 3. Continue dialog in same session; full history sent to ModelRouter
        chat.message_input.setText("What project did I mention?")
        chat.send_btn.click()
        assert window.wait_for_tasks() is True
        assert chat.current_session_id == first_sid
        assert len(desktop_env.ollama_calls) == 2
        second_call_messages = desktop_env.ollama_calls[-1]["messages"]
        assert any("project Alpha" in m["content"] for m in second_call_messages)
        assert any("What project did I mention?" in m["content"] for m in second_call_messages)

        # 4. Change session language to Kazakh
        chat.language_combo.setCurrentText("kk")
        assert window.wait_for_tasks() is True
        lang_resp = desktop_env.test_client.get(
            f"/api/v1/sessions/{first_sid}/language"
        )
        assert lang_resp.status_code == 200
        assert lang_resp.json()["language"] == "kk"

        # 5. Create second session and switch back to first session via history list
        chat.new_session_btn.click()
        assert window.wait_for_tasks() is True
        second_sid = chat.current_session_id
        assert second_sid is not None and second_sid != first_sid
        assert chat.session_list.count() == 2

        chat.load_session(first_sid, wait=True)
        assert chat.current_session_id == first_sid
        assert "project Alpha" in chat.transcript_view.toPlainText()
        assert "What project did I mention?" in chat.transcript_view.toPlainText()

        # 6. Delete second session
        chat.load_session(second_sid, wait=True)
        chat.delete_session_btn.click()
        assert window.wait_for_tasks() is True
        assert chat.current_session_id is None
        assert desktop_env.test_client.get(
            f"/api/v1/sessions/{second_sid}/messages"
        ).status_code == 404
        assert chat.session_list.count() == 1
    finally:
        window.close()


def test_desktop_connection_errors_handled_gracefully(
    qt_app,
    tmp_path: Path,
) -> None:
    def offline_handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    broken_api = LeonAPIClient(
        base_url="http://127.0.0.1:9999",
        client=httpx.Client(
            base_url="http://127.0.0.1:9999",
            transport=httpx.MockTransport(offline_handler),
        ),
    )
    window = LeonMainWindow(
        api_client=broken_api,
        settings_store=DesktopSettingsStore(tmp_path / "offline_settings.json"),
        auto_refresh=False,
    )
    window.show()
    try:
        assert window.refresh_connection_status(wait=True) is False
        assert window.connection_pill.text() == "Core Offline"
        assert window.connection_pill.property("status") == "error"
        assert window.error_banner.isVisible() is True
        assert "Could not connect" in window.error_label.text()

        # Sending chat while offline shows error cleanly without crashing
        window.clear_error()
        assert window.error_banner.isVisible() is False
        window.chat_view.message_input.setText("Are you there?")
        window.chat_view.send_btn.click()
        assert window.wait_for_tasks() is True
        assert window.error_banner.isVisible() is True
        assert window.chat_view.send_btn.isEnabled() is True
    finally:
        window.close()


def test_desktop_knowledge_upload_book_qa_sources_reindex_and_delete(
    qt_app,
    desktop_env: DesktopTestEnv,
) -> None:
    book_pdf = desktop_env.tmp_path / "mars_handbook.pdf"
    book_pdf.write_bytes(
        build_pdf_bytes(
            [
                "Chapter 1: Mercury orbits closest to the Sun with extreme temperatures.",
                "Chapter 2: Mars has two small natural moons named Phobos and Deimos.",
            ],
            title="Mars Handbook",
        )
    )

    window = LeonMainWindow(
        api_client=desktop_env.api_client,
        settings_store=desktop_env.settings_store,
    )
    try:
        window.navigate_to("knowledge", animate=False)
        assert window.wait_for_tasks() is True
        kb = window.knowledge_view

        # 1. Upload & index PDF
        kb.file_path_input.setText(str(book_pdf))
        kb.upload_btn.click()
        assert window.wait_for_tasks() is True
        assert kb.docs_list.count() == 1
        assert "mars_handbook.pdf" in kb.docs_list.item(0).text()

        # 2. Ask grounded question & verify source citations
        kb.query_input.setText("What are the two moons of Mars?")
        kb.ask_btn.click()
        assert window.wait_for_tasks() is True
        assert "Grounded Answer" in kb.answer_view.toPlainText()
        assert "Phobos" in kb.answer_view.toPlainText()
        assert kb.sources_list.count() >= 1
        first_source_text = kb.sources_list.item(0).text()
        assert "mars_handbook.pdf" in first_source_text
        assert "Page 2" in first_source_text

        # 3. Off-topic question shows no fabricated sources
        kb.query_input.setText("quantum superconductivity banana recipe")
        kb.ask_btn.click()
        assert window.wait_for_tasks() is True
        assert "No Matching Sources" in kb.answer_view.toPlainText()
        assert kb.sources_list.count() == 0

        # 4. Re-index and delete document
        kb.docs_list.setCurrentRow(0)
        kb.reindex_btn.click()
        assert window.wait_for_tasks() is True
        assert kb.docs_list.count() == 1

        kb.docs_list.setCurrentRow(0)
        kb.delete_doc_btn.click()
        assert window.wait_for_tasks() is True
        assert kb.docs_list.count() == 0
    finally:
        window.close()


def test_desktop_agents_execution_approvals_and_cancel(
    qt_app,
    desktop_env: DesktopTestEnv,
) -> None:
    window = LeonMainWindow(
        api_client=desktop_env.api_client,
        settings_store=desktop_env.settings_store,
    )
    window.show()
    try:
        window.navigate_to("agents", animate=False)
        assert window.wait_for_tasks() is True
        agents = window.agents_view

        # 1. Safe read-only File Agent task completes immediately
        read_state = agents.run_task(
            "Find and read readme.txt",
            agent_override="file",
            steps=[
                {"tool_name": "file_search", "arguments": {"pattern": "*.txt"}},
                {"tool_name": "file_read", "arguments": {"path": "readme.txt"}},
            ],
            wait=True,
        )
        assert read_state is not None
        assert read_state["status"] == "completed"
        assert "LEON Desktop workspace probe" in agents.steps_detail.toPlainText()
        assert agents.tasks_list.count() == 1

        # 2. Write task pauses for explicit approval, then completes on Approve click
        write_state = agents.run_task(
            "Create notes.txt",
            agent_override="file",
            steps=[
                {
                    "tool_name": "file_create",
                    "arguments": {
                        "path": "notes.txt",
                        "content": "Approved via Desktop UI",
                    },
                }
            ],
            wait=True,
        )
        assert write_state is not None
        assert write_state["status"] == "awaiting_approval"
        assert agents.approval_bar.isVisible() is True
        assert agents.pending_approval_id is not None
        assert not (desktop_env.workspace / "notes.txt").exists()

        agents.approve_btn.click()
        assert window.wait_for_tasks() is True
        assert agents.approval_bar.isVisible() is False
        assert (desktop_env.workspace / "notes.txt").read_text(
            encoding="utf-8"
        ) == "Approved via Desktop UI"

        # 3. Deny pending write task blocks file creation
        deny_state = agents.run_task(
            "Create blocked.txt",
            agent_override="file",
            steps=[
                {
                    "tool_name": "file_create",
                    "arguments": {"path": "blocked.txt", "content": "nope"},
                }
            ],
            wait=True,
        )
        assert deny_state is not None
        assert deny_state["status"] == "awaiting_approval"
        agents.deny_btn.click()
        assert window.wait_for_tasks() is True
        assert not (desktop_env.workspace / "blocked.txt").exists()
        assert "[denied]" in agents.steps_detail.toPlainText()
        assert "Denied in Desktop UI" in agents.steps_detail.toPlainText()

        # 4. Cancel pending task via Cancel button
        cancel_state = agents.run_task(
            "Create cancelled.txt",
            agent_override="file",
            steps=[
                {
                    "tool_name": "file_create",
                    "arguments": {"path": "cancelled.txt", "content": "never"},
                }
            ],
            wait=True,
        )
        assert cancel_state is not None
        assert cancel_state["status"] == "awaiting_approval"
        agents.cancel_task_btn.click()
        assert window.wait_for_tasks() is True
        assert "cancelled" in agents.steps_detail.toPlainText()
        assert not (desktop_env.workspace / "cancelled.txt").exists()
    finally:
        window.close()


def test_desktop_memory_settings_language_model_and_voice(
    qt_app,
    desktop_env: DesktopTestEnv,
) -> None:
    window = LeonMainWindow(
        api_client=desktop_env.api_client,
        settings_store=desktop_env.settings_store,
    )
    try:
        # --- Memory Management ---
        window.navigate_to("memory", animate=False)
        assert window.wait_for_tasks() is True
        mem = window.memory_view
        mem.allow_lt_checkbox.setChecked(True)
        mem.allow_auto_checkbox.setChecked(False)
        mem.save_consent_btn.click()
        assert window.wait_for_tasks() is True

        mem.category_combo.setCurrentText("project")
        mem.importance_spin.setValue(5)
        mem.memory_input.setText("LEON runs on Fedora 45 GNOME Wayland")
        mem.add_memory_btn.click()
        assert window.wait_for_tasks() is True

        mem.memory_input.setText("Preferred morning beverage is green tea")
        mem.add_memory_btn.click()
        assert window.wait_for_tasks() is True
        assert mem.entries_list.count() == 2

        mem.search_input.setText("Fedora")
        mem.search_btn.click()
        assert window.wait_for_tasks() is True
        assert mem.entries_list.count() == 1
        assert "Fedora 45" in mem.entries_list.item(0).text()

        mem.entries_list.setCurrentRow(0)
        mem.delete_btn.click()
        assert window.wait_for_tasks() is True
        mem.search_input.clear()
        mem.refresh_entries(wait=True)
        assert mem.entries_list.count() == 1

        # --- Settings: Global Language, Active Model, Theme ---
        window.navigate_to("settings", animate=False)
        assert window.wait_for_tasks() is True
        settings = window.settings_view
        settings.language_combo.setCurrentText("kk")
        settings.apply_lang_btn.click()
        assert window.wait_for_tasks() is True
        assert desktop_env.test_client.get(
            "/api/v1/preferences/language"
        ).json()["language"] == "kk"

        settings.model_combo.setCurrentText("qwen3:4b")
        settings.apply_model_btn.click()
        assert window.wait_for_tasks() is True
        assert desktop_env.test_client.get("/api/v1/models").json()[
            "active_model"
        ] == "qwen3:4b"
        assert "qwen3:4b" in window.connection_pill.text()

        settings.theme_combo.setCurrentText("light")
        assert window.settings.theme == "light"
        assert "#F6F5F0" in window.styleSheet()

        assert settings.test_connection(wait=True) is True

        # --- Voice Input, Output, Stop ---
        window.navigate_to("chat", animate=False)
        assert window.wait_for_tasks() is True
        chat = window.chat_view
        chat.voice_listen_btn.click()
        assert window.wait_for_tasks() is True
        assert "[Voice] как статус?" in chat.transcript_view.toPlainText()
        assert "Голосовой ответ LEON: как статус?" in chat.transcript_view.toPlainText()

        if EspeakNGTTSEngine().is_available():
            synth = chat.speak_last_reply(wait=True)
            assert synth is not None
            assert synth["engine"] == "espeak-ng"
            assert synth["duration_seconds"] > 0.1
            assert "Voice synthesized" in chat.session_meta_label.text()

        chat.stop_voice_btn.click()
        assert window.wait_for_tasks() is True
        assert "stopped" in chat.session_meta_label.text().lower()
    finally:
        window.close()


def test_desktop_close_and_restart_persists_settings_and_history(
    qt_app,
    desktop_env: DesktopTestEnv,
) -> None:
    # First run
    window1 = LeonMainWindow(
        api_client=desktop_env.api_client,
        settings_store=desktop_env.settings_store,
    )
    window1.navigate_to("chat", animate=False)
    assert window1.wait_for_tasks() is True
    window1.chat_view.message_input.setText("Persist across restart check")
    window1.chat_view.send_btn.click()
    assert window1.wait_for_tasks() is True
    saved_session_id = window1.chat_view.current_session_id
    assert saved_session_id is not None

    window1.navigate_to("settings", animate=False)
    assert window1.wait_for_tasks() is True
    window1.settings_view.theme_combo.setCurrentText("light")
    window1.settings_view.auto_speak_checkbox.setChecked(True)
    window1.settings_view.save_btn.click()
    assert window1.wait_for_tasks() is True
    window1.close()

    # Second run (restart)
    window2 = LeonMainWindow(
        api_client=desktop_env.api_client,
        settings_store=desktop_env.settings_store,
    )
    try:
        assert window2.wait_for_tasks() is True
        assert window2.settings.theme == "light"
        assert window2.settings.auto_speak_responses is True
        assert window2.settings.last_session_id == saved_session_id

        window2.navigate_to("chat", animate=False)
        assert window2.wait_for_tasks() is True
        assert window2.chat_view.current_session_id == saved_session_id
        assert "Persist across restart check" in window2.chat_view.transcript_view.toPlainText()
    finally:
        window2.close()


def test_desktop_long_running_chat_keeps_ui_responsive_and_shows_loading_indicators(
    qt_app,
    tmp_path: Path,
) -> None:
    """Phase 3: Slow inference must NEVER freeze the Qt main thread."""
    request_started = threading.Event()
    release_response = threading.Event()

    def slow_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/chat":
            request_started.set()
            release_response.wait(timeout=3.0)
            return httpx.Response(
                200,
                json={
                    "session_id": "slow-sess-1",
                    "message": "Completed after async delay",
                    "provider": "ollama",
                    "model": "qwen3:8b",
                    "language": "en",
                },
            )
        if request.url.path == "/api/v1/sessions":
            return httpx.Response(
                200,
                json={
                    "sessions": [
                        {
                            "session_id": "slow-sess-1",
                            "title": "Slow Test",
                            "language": "en",
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"status": "ok"})

    slow_api = LeonAPIClient(
        base_url="http://127.0.0.1:8000",
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(slow_handler),
        ),
    )
    window = LeonMainWindow(
        api_client=slow_api,
        settings_store=DesktopSettingsStore(tmp_path / "slow_settings.json"),
        auto_refresh=False,
    )
    window.show()
    try:
        window.navigate_to("chat", animate=False, refresh=False)
        chat = window.chat_view
        chat.message_input.setText("Run a slow inference turn")

        t0 = time.monotonic()
        chat.send_btn.click()
        click_elapsed = time.monotonic() - t0
        # Click must return immediately without blocking on HTTP I/O
        assert click_elapsed < 0.15
        assert request_started.wait(timeout=2.0) is True

        # Loading indicators and inline cancel control are visible while in flight
        assert window.busy_bar.isVisible() is True
        assert chat.cancel_send_btn.isVisible() is True
        assert chat.send_btn.isEnabled() is False

        # Prove main GUI event loop stays live: QTimer ticks AND navigation works mid-request
        ticks = {"count": 0}
        timer = QTimer(window)
        timer.setInterval(10)
        timer.timeout.connect(lambda: ticks.__setitem__("count", ticks["count"] + 1))
        timer.start()

        window.navigate_to("home", animate=False, refresh=False)
        assert window.current_page == "home"
        deadline = time.monotonic() + 0.12
        while time.monotonic() < deadline:
            QCoreApplication.processEvents()
            time.sleep(0.005)
        timer.stop()
        assert ticks["count"] >= 3

        window.navigate_to("chat", animate=False, refresh=False)
        assert window.current_page == "chat"

        # Now let the slow backend reply complete
        release_response.set()
        assert window.wait_for_tasks(timeout_ms=5000) is True

        assert window.busy_bar.isVisible() is False
        assert chat.cancel_send_btn.isVisible() is False
        assert chat.send_btn.isEnabled() is True
        assert "Completed after async delay" in chat.transcript_view.toPlainText()
    finally:
        release_response.set()
        window.close()


def test_desktop_cancel_in_flight_chat_discards_stale_reply(
    qt_app,
    tmp_path: Path,
) -> None:
    """Phase 3: Cancelling an active chat request restores UI and drops late reply."""
    request_started = threading.Event()
    release_response = threading.Event()

    def slow_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/chat":
            request_started.set()
            release_response.wait(timeout=2.0)
            return httpx.Response(
                200,
                json={
                    "session_id": "cancelled-sess",
                    "message": "STALE REPLY MUST NEVER APPEAR",
                    "provider": "ollama",
                    "model": "qwen3:8b",
                    "language": "en",
                },
            )
        return httpx.Response(200, json={"status": "ok"})

    api = LeonAPIClient(
        base_url="http://127.0.0.1:8000",
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(slow_handler),
        ),
    )
    window = LeonMainWindow(
        api_client=api,
        settings_store=DesktopSettingsStore(tmp_path / "cancel_settings.json"),
        auto_refresh=False,
    )
    window.show()
    try:
        window.navigate_to("chat", animate=False, refresh=False)
        chat = window.chat_view
        chat.message_input.setText("Cancel this request")
        chat.send_btn.click()
        assert request_started.wait(timeout=2.0) is True
        assert chat.cancel_send_btn.isVisible() is True

        # User clicks inline Cancel button mid-flight
        chat.cancel_send_btn.click()
        release_response.set()
        assert window.wait_for_tasks(timeout_ms=5000) is True

        assert chat.send_btn.isEnabled() is True
        assert chat.cancel_send_btn.isVisible() is False
        assert window.busy_bar.isVisible() is False
        assert window.error_banner.isVisible() is False
        assert "cancelled" in chat.session_meta_label.text().lower()
        assert "STALE REPLY" not in chat.transcript_view.toPlainText()
        # Unsent user text preserved in composer so the user does not lose their prompt
        assert chat.message_input.text() == "Cancel this request"
    finally:
        release_response.set()
        window.close()


def test_desktop_reconnect_button_recovers_from_offline_to_online(
    qt_app,
    tmp_path: Path,
) -> None:
    """Phase 3: Left-rail Reconnect button recovers connection status asynchronously."""
    state = {"online": False}

    def toggle_handler(request: httpx.Request) -> httpx.Response:
        if not state["online"]:
            raise httpx.ConnectError("Connection refused")
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "provider": "ollama",
                "model": "qwen3:8b",
                "provider_status": "connected",
            },
        )

    api = LeonAPIClient(
        base_url="http://127.0.0.1:8000",
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(toggle_handler),
        ),
    )
    window = LeonMainWindow(
        api_client=api,
        settings_store=DesktopSettingsStore(tmp_path / "reconnect_settings.json"),
        auto_refresh=False,
    )
    window.show()
    try:
        window.reconnect_btn.click()
        assert window.wait_for_tasks(timeout_ms=5000) is True
        assert window.connection_pill.text() == "Core Offline"
        assert window.connection_pill.property("status") == "error"
        assert window.error_banner.isVisible() is True

        state["online"] = True
        window.reconnect_btn.click()
        assert window.wait_for_tasks(timeout_ms=5000) is True
        assert window.connection_pill.property("status") == "ok"
        assert "qwen3:8b" in window.connection_pill.text()
        assert window.error_banner.isVisible() is False
    finally:
        window.close()


def test_desktop_close_during_inflight_request_shuts_down_cleanly(
    qt_app,
    tmp_path: Path,
) -> None:
    """Phase 3: Closing window mid-request cancels active workers without crashes."""
    request_started = threading.Event()
    release_response = threading.Event()

    def slow_handler(_: httpx.Request) -> httpx.Response:
        request_started.set()
        release_response.wait(timeout=0.5)
        return httpx.Response(
            200,
            json={
                "session_id": "shutdown-sess",
                "message": "late reply after close",
                "provider": "ollama",
                "model": "qwen3:8b",
                "language": "en",
            },
        )

    api = LeonAPIClient(
        base_url="http://127.0.0.1:8000",
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(slow_handler),
        ),
    )
    settings_path = tmp_path / "shutdown_settings.json"
    window = LeonMainWindow(
        api_client=api,
        settings_store=DesktopSettingsStore(settings_path),
        auto_refresh=False,
    )
    window.show()
    window.navigate_to("chat", animate=False, refresh=False)
    window.chat_view.message_input.setText("Close while running")
    window.chat_view.send_btn.click()
    assert request_started.wait(timeout=2.0) is True
    assert window.task_runner.active_count >= 1

    # Release shortly so pool finishes cleanly during closeEvent waitForDone
    threading.Timer(0.05, release_response.set).start()
    window.close()
    assert window.task_runner.active_count == 0
    assert settings_path.exists()
