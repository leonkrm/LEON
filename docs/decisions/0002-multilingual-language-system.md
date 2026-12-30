# ADR-0002: Multilingual Language Detection & Policy Subsystem

**Date:** 2026-12-30  
**Status:** Accepted (Stage 4)

## Context

LEON must reliably support five core languages (`ru`, `kk`, `en`, `ko`, `zh`) with extensibility for future languages (such as Uzbek `uz`). Relying solely on a static system prompt is insufficient because:

1. Short, ambiguous, or mixed-language messages easily cause 8B local models to drift into the wrong output language.
2. Explicit user/session language preferences must be persisted and protected from accidental overwrite by incoming message text.
3. Language handling must remain decoupled from FastAPI and independent of any specific LLM backend.

## Library Comparison

| Library | `ru/kk/en/ko/zh` (+ `uz`) | Short & Mixed Text | Python 3.13 / Linux | Decision |
|---|---|---|---|---|
| `lingua-language-detector` (`2.2.0`) | Full support (`RUSSIAN`, `KAZAKH`, `ENGLISH`, `KOREAN`, `CHINESE`, `UZBEK`) | Built specifically for short texts; native `detect_multiple_languages_of()` and subset restriction | Prebuilt `cp313-manylinux` wheel, deterministic, zero GPU VRAM | **Selected** |
| `langdetect` | No Kazakh (`kk`) or Uzbek (`uz`) | Non-deterministic; weak on short text; no mixed-language spans | Pure Python | Rejected |
| `py3langid` / `langid` | Supports 5 languages | Frequent `ru`/`kk` confusion on short phrases; no mixed-language spans | Unmaintained | Rejected |
| `fasttext` | Supports 5 languages | Requires external `.bin`/`.ftz` download; no span splitting | C++ / Python 3.13 wheel friction | Rejected |
| `pycld3` | Supports 5 languages | Mixed text limited | Known protobuf/C++ build breakage on Python 3.12+ | Rejected |

## Decision

1. Adopt `lingua-language-detector` restricted strictly to active languages from `configs/languages.yaml`, paired with a deterministic script & short-word layer (`core/language/detector.py`) for Hangul (`ko`), Hanzi (`zh`), Kazakh-specific Cyrillic (`ә, ғ, қ, ң, ө, ұ, ү, һ, і`), semantic weighting of CJK/Hangul vs Latin code-switching, and explicit ambiguity detection for neutral/short inputs (`ok`, `123`, `API`, emojis).
2. Enforce strict language precedence in `core/language/service.py`:
   - explicit per-request language -> explicit session preference -> explicit global user preference -> auto-detected message language -> last detected session language (for ambiguous turns) -> `auto`.
   - When a user explicitly pins a preference (session or global), incoming messages in another language never overwrite that preference.
3. Prepare structured per-turn language instructions (`core/language/prompt_builder.py`) delivered cleanly to `ConversationManager` and `ModelRouter`.
4. Keep `uz` declaratively registered in `configs/languages.yaml` as `enabled: false` (`status: planned`) so future languages require configuration rather than code rewrites.

## Known Limitations

- `lingua-language-detector` wheel is ~170 MB on disk (bundles models for 75 languages, though runtime loads only active languages).
- Kazakh text written without Kazakh-specific Cyrillic letters (plain Russian keyboard transliteration) or in Latin script can still resemble Russian/English on very short 1-2 word phrases.
- Local `qwen3:8b` (`Q4_K_M`, 8.2B) has strong quality on `en`, `zh`, `ru`, good quality on `ko`, and noticeably lower fluency/vocabulary depth on `kk` compared to larger models.
