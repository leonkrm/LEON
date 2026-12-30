import base64
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from core.language import LanguageService, load_language_registry
from core.orchestrator.main import app, get_voice_session_manager
from modules.speech import (
    CoreReply,
    EspeakNGTTSEngine,
    SpeechLanguageBridge,
    VoiceSessionManager,
    generate_pcm_wav,
)
from tests.unit.test_voice_session_manager import (
    FakeAudioInput,
    FakeAudioOutput,
    FakeSTTEngine,
)


def test_speech_api_end_to_end_real_tts_and_voice_session_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "speech_mem.db"))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "speech_kb.db"))

    tts_engine = EspeakNGTTSEngine()
    if not tts_engine.is_available():
        pytest.skip("espeak-ng binary is not installed")

    async def responder(
        text: str,
        chat_session_id: str | None,
        response_language: str,
        language_instruction: str | None,
    ) -> CoreReply:
        return CoreReply(
            text=f"Привет! Я услышал: {text}",
            chat_session_id=chat_session_id or "linked-chat-1",
            language=response_language,
        )

    voice_manager = VoiceSessionManager(
        audio_input=FakeAudioInput(),
        stt_engine=FakeSTTEngine(
            transcript="Леон, проверь статус системы",
            detected_language="ru",
        ),
        tts_engine=tts_engine,
        audio_output=FakeAudioOutput(),
        core_responder=responder,
        language_bridge=SpeechLanguageBridge(
            LanguageService(registry=load_language_registry())
        ),
    )

    app.dependency_overrides[get_voice_session_manager] = lambda: voice_manager
    try:
        with TestClient(app) as client:
            # 1. Status endpoint
            status_resp = client.get("/api/v1/speech/status")
            assert status_resp.status_code == 200
            status_body = status_resp.json()
            assert status_body["tts"]["engine"] == "espeak-ng"
            assert status_body["tts"]["available"] is True
            assert "леон" in status_body["wake_words"]

            # 2. Direct real TTS synthesis endpoint
            synth_resp = client.post(
                "/api/v1/speech/synthesize",
                json={"text": "Сәлем, мен Леонмын.", "language": "kk"},
            )
            assert synth_resp.status_code == 200
            synth_body = synth_resp.json()
            assert synth_body["language"] == "kk"
            assert synth_body["duration_seconds"] > 0.2
            decoded_wav = base64.b64decode(synth_body["audio_base64"])
            assert decoded_wav.startswith(b"RIFF")

            # 3. Create voice session with wake word enabled
            sess_resp = client.post(
                "/api/v1/speech/sessions",
                json={"language": "auto", "require_wake_word": True},
            )
            assert sess_resp.status_code == 201
            vsid = sess_resp.json()["voice_session_id"]

            # 4. Silence WAV returns HTTP 422
            silent_b64 = base64.b64encode(
                generate_pcm_wav(duration_seconds=1.0, amplitude=0.0)
            ).decode("ascii")
            silent_resp = client.post(
                f"/api/v1/speech/sessions/{vsid}/turn",
                json={"audio_base64": silent_b64, "play_audio": False},
            )
            assert silent_resp.status_code == 422

            # 5. Restart after error and run valid voice turn with real espeak-ng TTS output
            restart_resp = client.post(f"/api/v1/speech/sessions/{vsid}/restart")
            assert restart_resp.status_code == 200
            assert restart_resp.json()["state"] == "idle"

            good_b64 = base64.b64encode(
                generate_pcm_wav(duration_seconds=1.0, amplitude=0.25)
            ).decode("ascii")
            turn_resp = client.post(
                f"/api/v1/speech/sessions/{vsid}/turn",
                json={"audio_base64": good_b64, "play_audio": True},
            )
            assert turn_resp.status_code == 200
            turn_body = turn_resp.json()
            assert turn_body["wake_word_detected"] is True
            assert turn_body["transcript"] == "проверь статус системы"
            assert turn_body["response_language"] == "ru"
            assert turn_body["tts_engine"] == "espeak-ng"
            assert turn_body["playback_completed"] is True
            assert base64.b64decode(turn_body["audio_base64"]).startswith(b"RIFF")

            # 6. Stop and delete session
            stop_resp = client.post(f"/api/v1/speech/sessions/{vsid}/stop")
            assert stop_resp.status_code == 200

            del_resp = client.delete(f"/api/v1/speech/sessions/{vsid}")
            assert del_resp.status_code == 200
            assert client.delete(f"/api/v1/speech/sessions/{vsid}").status_code == 404
    finally:
        app.dependency_overrides.clear()
