"""Speech STT/TTS synthesis and Voice Session endpoints."""

import base64

from fastapi import APIRouter, Body, Depends, HTTPException

from core.conversation.manager import DEFAULT_LANGUAGE
from core.language import LanguageService, UnsupportedLanguageError
from core.orchestrator.dependencies import (
    get_language_service,
    get_voice_session_manager,
)
from core.orchestrator.schemas import (
    SpeechSynthesizeRequest,
    VoiceListenRequest,
    VoiceSessionCreateRequest,
    VoiceTurnAudioRequest,
)
from core.orchestrator.serializers import serialize_voice_session
from modules.speech import (
    AudioClip,
    AudioDeviceError,
    AudioQualityError,
    MicrophoneNotFoundError,
    STTError,
    SpeechError,
    SpeechMemoryGuard,
    TTSError,
    VoiceSessionManager,
    VoiceSessionNotFoundError,
)


router = APIRouter(tags=["speech"])


@router.get("/api/v1/speech/status")
async def speech_status(
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    budget = SpeechMemoryGuard().snapshot()
    return {
        "audio_input": {
            "backend": voice_manager.audio_input.backend_name,
            "available": voice_manager.audio_input.is_available(),
            "has_microphone": voice_manager.audio_input.has_microphone(),
        },
        "audio_output": {
            "backend": voice_manager.audio_output.backend_name,
            "available": voice_manager.audio_output.is_available(),
            "playing": voice_manager.audio_output.is_playing(),
        },
        "stt": {
            "engine": voice_manager.stt_engine.engine_name,
            "device": voice_manager.stt_engine.device,
            "available": voice_manager.stt_engine.is_available(),
            "supported_languages": list(
                voice_manager.stt_engine.supported_languages
            ),
        },
        "tts": {
            "engine": voice_manager.tts_engine.engine_name,
            "device": voice_manager.tts_engine.device,
            "available": voice_manager.tts_engine.is_available(),
            "supported_languages": list(
                voice_manager.tts_engine.supported_languages
            ),
        },
        "wake_words": list(voice_manager.wake_word_detector.wake_words),
        "hardware": {
            "available_ram_mb": budget.available_ram_mb,
            "free_vram_mb": budget.free_vram_mb,
        },
    }


@router.post("/api/v1/speech/sessions", status_code=201)
async def create_voice_session(
    payload: VoiceSessionCreateRequest | None = Body(default=None),
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    req = payload or VoiceSessionCreateRequest()
    try:
        session = voice_manager.create_session(
            language=req.language,
            require_wake_word=req.require_wake_word,
            chat_session_id=req.chat_session_id,
        )
    except UnsupportedLanguageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return serialize_voice_session(session)


@router.post("/api/v1/speech/sessions/{voice_session_id}/turn")
async def process_voice_turn(
    voice_session_id: str,
    payload: VoiceTurnAudioRequest,
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    try:
        wav_bytes = base64.b64decode(payload.audio_base64, validate=True)
    except Exception as error:
        raise HTTPException(
            status_code=422,
            detail="audio_base64 must be valid base64-encoded WAV data",
        ) from error

    try:
        turn = await voice_manager.process_audio_turn(
            voice_session_id,
            AudioClip(wav_bytes=wav_bytes, source="api"),
            play_audio=payload.play_audio,
        )
    except VoiceSessionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except AudioQualityError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (MicrophoneNotFoundError, AudioDeviceError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (STTError, TTSError, SpeechError) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    return {
        "voice_session_id": turn.voice_session_id,
        "chat_session_id": turn.chat_session_id,
        "transcript": turn.transcript,
        "response_text": turn.response_text,
        "detected_language": turn.detected_language,
        "response_language": turn.response_language,
        "wake_word_detected": turn.wake_word_detected,
        "skipped_no_wake_word": turn.skipped_no_wake_word,
        "playback_completed": turn.playback_completed,
        "interrupted": turn.interrupted,
        "warnings": list(turn.warnings),
        "audio_base64": (
            base64.b64encode(turn.audio.wav_bytes).decode("ascii")
            if turn.audio is not None
            else None
        ),
        "tts_engine": turn.audio.engine if turn.audio is not None else None,
        "tts_duration_seconds": (
            turn.audio.duration_seconds if turn.audio is not None else None
        ),
    }


@router.post("/api/v1/speech/sessions/{voice_session_id}/stop")
async def stop_voice_playback(
    voice_session_id: str,
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    try:
        session = await voice_manager.stop_playback(voice_session_id)
    except VoiceSessionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return serialize_voice_session(session)


@router.post("/api/v1/speech/sessions/{voice_session_id}/restart")
async def restart_voice_session(
    voice_session_id: str,
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    try:
        session = await voice_manager.restart_session(voice_session_id)
    except VoiceSessionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return serialize_voice_session(session)


@router.delete("/api/v1/speech/sessions/{voice_session_id}")
async def delete_voice_session(
    voice_session_id: str,
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    deleted = voice_manager.delete_session(voice_session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Voice session not found")
    return {"voice_session_id": voice_session_id, "status": "deleted"}


@router.post("/api/v1/speech/synthesize")
async def synthesize_speech(
    payload: SpeechSynthesizeRequest,
    language_service: LanguageService = Depends(get_language_service),
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    try:
        lang = language_service.normalize(payload.language, allow_auto=True)
    except UnsupportedLanguageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    if lang == DEFAULT_LANGUAGE:
        detected = language_service.detect(payload.text).detected_language
        lang = detected or "en"

    try:
        synthesized = await voice_manager.tts_engine.synthesize(
            payload.text,
            language=lang,
            speed=payload.speed,
        )
    except TTSError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    return {
        "language": synthesized.language,
        "engine": synthesized.engine,
        "voice": synthesized.voice,
        "sample_rate": synthesized.sample_rate,
        "duration_seconds": synthesized.duration_seconds,
        "audio_base64": base64.b64encode(synthesized.wav_bytes).decode("ascii"),
    }


@router.post("/api/v1/speech/sessions/{voice_session_id}/listen")
async def listen_voice_turn(
    voice_session_id: str,
    payload: VoiceListenRequest | None = Body(default=None),
    voice_manager: VoiceSessionManager = Depends(get_voice_session_manager),
):
    req = payload or VoiceListenRequest()
    try:
        turn = await voice_manager.listen_and_respond(
            voice_session_id,
            duration_seconds=req.duration_seconds,
            play_audio=req.play_audio,
        )
    except VoiceSessionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except AudioQualityError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (MicrophoneNotFoundError, AudioDeviceError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (STTError, TTSError, SpeechError) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    return {
        "voice_session_id": turn.voice_session_id,
        "chat_session_id": turn.chat_session_id,
        "transcript": turn.transcript,
        "response_text": turn.response_text,
        "detected_language": turn.detected_language,
        "response_language": turn.response_language,
        "wake_word_detected": turn.wake_word_detected,
        "skipped_no_wake_word": turn.skipped_no_wake_word,
        "playback_completed": turn.playback_completed,
        "interrupted": turn.interrupted,
        "warnings": list(turn.warnings),
    }
