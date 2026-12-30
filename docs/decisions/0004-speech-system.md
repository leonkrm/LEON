# ADR-0004: Independent Speech System & Engine Comparison

**Date:** 2026-12-30  
**Status:** Accepted (Stage 7)

## Hardware Context

- OS: Fedora 45 / GNOME Wayland (PipeWire native audio stack: `pw-record`, `pw-play`, `arecord`, `aplay`, `espeak-ng 1.52.0`).
- RAM: 16 GB (~5.6 GB available under typical desktop workload).
- GPU: NVIDIA RTX 4050 Laptop (6 GB VRAM), where `qwen3:8b` (`Q4_K_M`, ~5.2 GB) consumes nearly the entire VRAM budget.

## STT Engine Comparison

| Engine | Target Languages (`ru/kk/en/ko/zh`) | Memory / GPU | Notes | Decision |
|---|---|---|---|---|
| `faster-whisper` (CTranslate2 `int8` CPU) | All 5 supported (`kk` stronger on `small`+, weaker on `tiny`) | ~150–600 MB RAM, **0 MB VRAM** on CPU `int8` | Lazy-loaded behind `STTEngine` Protocol with `SpeechMemoryGuard`; avoids GPU VRAM collision with `qwen3:8b` | **Selected neural STT adapter** |
| `openai-whisper` (PyTorch) | All 5 | Requires PyTorch (2–4 GB disk, >1.5 GB RAM/VRAM) | Too heavy alongside local LLM | Rejected |
| `vosk` | Separate models per language; inconsistent `kk`/`ko` | ~50 MB × 5 languages | Poor fit for seamless 5-language switching | Rejected |
| `whisper.cpp` | All 5 | Low RAM/VRAM | Good future backend behind `STTEngine` | Future option |

## TTS Engine Comparison

| Engine | Target Languages (`ru/kk/en/ko/zh`) | Quality & Latency | Footprint | Decision |
|---|---|---|---|---|
| `espeak-ng` (`1.52.0`, preinstalled on Fedora 45) | Built-in voices for all 5 (`ru`, `kk`, `en`, `ko`, `cmn`/`zh`) | Synthetic, deterministic, ~20 ms | **0 MB VRAM**, ~5 MB RAM, offline immediately | **Selected baseline local TTS** (verified on real WAV output across all 5 languages) |
| `piper-tts` (ONNX CPU) | Natural voices for `ru`, `en`, `zh`, community `kk`; limited `ko` | Natural neural speech | ~60–150 MB RAM, **0 MB VRAM**, requires `.onnx` voice downloads | **Selected primary neural TTS adapter** (`HybridTTSEngine` with automatic fallback to `espeak-ng`) |
| `Coqui XTTS v2` / `Bark` | Missing `kk` | High quality | 2–4 GB VRAM -> OOMs 6 GB GPU with `qwen3:8b` | Rejected |

## Audio I/O & Wake Word Decisions

- Audio capture and playback use Fedora's native PipeWire/ALSA tools (`pw-record`/`pw-play` with `parecord`/`paplay`/`arecord`/`aplay` fallback, `shell=False`) behind `AudioInputBackend` and `AudioOutputBackend` protocols, enabling instant process termination for playback interruption and fully mocked unit tests without a physical microphone.
- Wake word `"Леон"` (with multilingual variants `leon`, `леон`, `레온`, `里昂`) is implemented behind `WakeWordDetector` so an always-on CPU ONNX acoustic keyword spotter (e.g. OpenWakeWord) can be attached later.
- Language detection integrates cleanly with Stage 4 `LanguageService` without overriding explicitly locked user/session language preferences.
