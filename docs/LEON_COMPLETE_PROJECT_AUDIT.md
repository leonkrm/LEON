# LEON — Complete Project Audit & Development Status

**Дата аудита:** 2026-12-30  
**Рабочая директория:** `/home/leonkerim/LEON`  
**Репозиторий:** `https://github.com/leonkrm/LEON` (ветка `main`, единственный коммит `f7050d5`)  
**Объём кодовой базы:** `212` видимых файлов, `153` Python-файла, `31 530` строк Python-кода  
**Режим аудита:** строго read-only анализ, безопасный прогон существующих тестов и диагностик; исходный код, зависимости, `.bak`-файлы и системные настройки Fedora не изменялись; `git commit`/`git push` не выполнялись.

---

## 1. Executive Summary

Проект **LEON** прошёл путь от первичного каркаса (коммит `f7050d5`) до работоспособного локально-гибридного ядра версии `1.0.0` с **61 HTTP-маршрутом FastAPI**, постоянным хранилищем **SQLite** (с миграциями и бэкапами), **гибридным Model Router** поверх локального **Ollama + Qwen 3 8B**, **5-язычной подсистемой** (`ru`, `kk`, `en`, `ko`, `zh`), локальной **RAG/Knowledge Base**, безопасной **Agent & Tools System**, базовой подсистемой **Speech**, нативным **Wayland Desktop-приложением (`PySide6`)**, независимыми модулями **Vision** и **Integrations**, слоем **Security & Reliability** и первым исследовательским компонентом **Model Lab (Tokenizer)**.

Все **182** автоматизированных теста проходят (`174` офлайн-теста LEON + `1` live-тест Ollama/Qwen 3 8B + `7` тестов Model Lab), статический анализ подтвердил отсутствие циклических зависимостей, `TODO`/`FIXME`, `shell=True`, `yaml.load()`, `pickle` и утечек секретов в кандидатах коммита.

Вместе с тем аудит выявил **существенные ограничения и технический долг**, не позволяющие считать платформу полностью завершённой без целевых доработок:

1. **Весь код этапов 0–11 и Model Lab не зафиксирован в Git** — в истории только начальный коммит `f7050d5`, а `6` файлов изменены и `>185` файлов находятся в статусе `untracked`.
2. **Права локального хранилища на диске:** каталог `data/` создан с правами `0777`, файлы `data/leon_memory.db` и `data/leon_knowledge.db` — `0644`, локальный `.env` — `0644` (доступны на чтение другим локальным пользователям).
3. **Неустановленные runtime-движки и непроверенные живые интеграции:**
   - В Ollama установлена только текстовая модель `qwen3:8b`; мультимодальная VLM (`qwen2.5vl:7b`) **не установлена** — описание изображений VLM проверено только на моках.
   - `faster-whisper` (STT) и `piper` (нейросетевой TTS) **не установлены** — вживую подтверждён только `espeak-ng` TTS; захват реальной речи с физического микрофона не проверен.
   - Знания/RAG по умолчанию используют лексический CPU feature-hashing (`leon-multilingual-hash-384`), а не нейросетевые dense-эмбеддинги.
4. **Архитектурный долг ядра и GUI:**
   - `core/orchestrator/main.py` вырос до **2 656 строк** в одном файле.
   - `apps/desktop/` выполняет HTTP-запросы **синхронно в главном GUI-потоке Qt** (риск «замерзания» окна во время долгих ответов Qwen 3 8B), отсутствует потоковый вывод (SSE/WebSocket streaming), и нет экранов для Vision, Integrations, Backups и Kill Switch.
5. **Незавершённые направления полной концепции:** `Model Lab` выполнен на `1/10` (только Tokenizer), `apps/web/` и `apps/mobile/` находятся в состоянии `SCAFFOLDED` (`.gitkeep`).

- **Готовность ядра Release 1.0 (модули 1–12):** **86.6%**
- **Готовность полной платформы LEON (все 15 модулей):** **76.8%**

---

## 2. Project Overview

**LEON** — персональная модульная AI-платформа с локально-гибридной архитектурой («modular monolith» с общим FastAPI-ядром и независимыми доменными модулями):

- **Приватность и локальность по умолчанию:** локальный инференс через Ollama (`qwen3:8b`), локальные SQLite-базы, loopback-доступ (`127.0.0.1`), отсутствие автоматических платных облачных вызовов.
- **Контроль пользователя:** явное согласие на долговременную память, запрет хранения открытых секретов, явное подтверждение write-операций агентов, политика `default-deny` для камер и устройств, аварийный Kill Switch агентов.
- **Многоязычность:** обязательные 5 языков — русский (`ru`), казахский (`kk`), английский (`en`), корейский (`ko`), китайский (`zh`); узбекский (`uz`) заложен в `configs/languages.yaml` со статусом `planned` (`enabled: false`).
- **Жёсткая изоляция от `LEON-STORE-AI`:** проект видеонаблюдения `LEON-STORE-AI` не смешан с LEON Core; AST-тесты подтверждают нулевые ссылки и нулевые импорты.

---

## 3. Environment & Infrastructure

Фактические замеры на целевой машине (2026-12-30):

| Параметр | Фактическое значение | Примечание |
| :--- | :--- | :--- |
| **ОС и ядро** | `Fedora release 45 (Forty Five)`, `Linux 7.3.11-300.fc45.x86_64` | GNOME Wayland |
| **CPU** | `12th Gen Intel(R) Core(TM) i7-12700H` | 14 ядер / 20 потоков |
| **RAM / Swap** | `15 GiB` RAM (`5.1 GiB` доступно), `8.0 GiB` Swap (`6.7 GiB` свободно) | Ограничивает одновременные тяжёлые CPU-процессы |
| **GPU** | `NVIDIA GeForce RTX 4050 Laptop GPU`, `6141 MiB` VRAM (`9 MiB` занято, `5814 MiB` свободно), драйвер `620.85.02` | Вмещает только **1** квантизованную 8B-модель (~5.2 GB) |
| **Python (система vs `.venv`)** | `/usr/bin/python3` = `3.15.3`; `.venv/bin/python` = `3.13.18` | Критично всегда использовать `.venv/bin/python` |
| **Ollama** | `/usr/local/bin/ollama`, версия `0.40.26` | Сервис активен на `127.0.0.1:11434` |
| **Установленные модели Ollama** | `qwen3:8b` (`500a1f067a9f`, `5.2 GB`, Q4_K_M) | Vision-модели (`qwen2.5vl:7b`) и embedding-модели (`bge-m3`) не загружены |
| **Аудио-утилиты Fedora** | `/usr/bin/espeak-ng`, `/usr/bin/pw-record`, `/usr/bin/pw-play` | `piper` и `faster-whisper` отсутствуют |
| **Зависимости `.venv`** | `35` пакетов: `fastapi 0.170.3`, `uvicorn 0.58.0`, `httpx 0.29.0`, `pydantic 2.14.4`, `PyYAML 6.0.5`, `lingua-language-detector 2.2.0`, `pypdf 7.4.2`, `pillow 12.3.0`, `PySide6_Essentials 6.12.1`, `pytest 9.2.0`, `pytest-asyncio 1.5.0` | `.venv/bin/pip check` -> `No broken requirements found.` |
| **ML-библиотеки (Model Lab)** | `numpy`, `torch`, `scipy`, `tokenizers` — **не установлены** | Для Model Lab шагов 3–10 потребуется `numpy` или `torch` |

---

## 4. Actual Project Structure

Актуальное дерево проекта (без `.git/`, `.venv/`, `__pycache__/`, `.pytest_cache/`):

```text
~/LEON/
├── .env (0644, ignored)           ├── .env.example              ├── .gitignore
├── README.md                      ├── pytest.ini                ├── scripts/run_desktop.py
├── requirements.txt               ├── requirements-desktop.txt  ├── requirements-dev.txt
├── configs/
│   ├── languages.yaml             └── models.yaml
├── core/
│   ├── config.py
│   ├── conversation/manager.py
│   ├── language/                  (detector.py, models.py, prompt_builder.py, registry.py, service.py, exceptions.py)
│   ├── model_router/              (config.py, errors.py, ollama_client.py, provider.py, router.py, types.py,
│   │                               providers/{ollama.py, cloud_base.py}, ollama_client.py.bak)
│   ├── orchestrator/              (main.py [2656 LOC], main.py.bak)
│   ├── reliability/               (backup.py)
│   └── security/                  (file_guard.py, logging_filter.py, middleware.py, prompt_guard.py)
├── modules/
│   ├── memory/                    (models.py, repository.py, sqlite_repository.py, migrations.py,
│   │                               migrations/{001,002}.sql, security.py, selector.py, service.py, exceptions.py)
│   ├── knowledge/                 (loaders.py, chunker.py, embeddings.py, vector_store.py, retriever.py,
│   │                               rag.py, security.py, hardware.py, interfaces.py, models.py, exceptions.py)
│   ├── agent/                     (agents.py, orchestrator.py, executor.py, permissions.py, registry.py,
│   │                               security.py, state.py, history.py, models.py, exceptions.py,
│   │                               tools/{research,coding,file,system}_tools.py)
│   ├── speech/                    (audio_input.py, audio_output.py, audio_utils.py, stt.py, tts.py,
│   │                               wake_word.py, language_bridge.py, hardware.py, session_manager.py, models.py, exceptions.py)
│   ├── vision/                    (loader.py, features.py, providers.py, resource_guard.py, pipeline.py,
│   │                               service.py, types.py, exceptions.py)
│   └── integrations/              (base.py, adapters.py, manager.py, types.py, exceptions.py)
├── apps/
│   ├── desktop/                   (main.py, main_window.py, api_client.py, settings_store.py, theme.py,
│   │                               widgets/{home,chat,knowledge,agents,memory,settings}_view.py)
│   ├── web/.gitkeep               (пусто)
│   └── mobile/.gitkeep            (пусто)
├── model-lab/
│   ├── README.md, pytest.ini
│   ├── lab_utils/                 (resources.py, reproducibility.py)
│   ├── tokenizer/                 (base.py, char_tokenizer.py, bpe_tokenizer.py, metrics.py, experiment_01.py)
│   ├── experiments/01_tokenizer/  (config.json, results.json)
│   ├── docs/01_tokenizer.md
│   ├── tests/test_01_tokenizer.py
│   └── datasets/, finetuning/, pretraining/, transformer/  (только .gitkeep)
├── docs/
│   ├── API.md, INSTALL_AND_RUN.md, PROJECT_AUDIT.md, RECOVERY.md, SECURITY_AND_RELIABILITY_AUDIT.md
│   ├── architecture/              (AGENT.md, LEON_LLM.md, MEMORY.md, SYSTEM_ARCHITECTURE.md, VISION_AND_INTEGRATIONS.md)
│   ├── decisions/                 (README.md, 0001–0006 ADR)
│   └── research/                  (пустой каталог)
├── tests/
│   ├── conftest.py, fixtures/knowledge/{architecture_guide.md, multilingual_notes.txt}
│   ├── unit/        (19 файлов)   ├── integration/ (10 файлов)
│   ├── security/    (1 файл)      ├── reliability/ (1 файл)     └── e2e/ (1 файл)
└── data/ (ignored, runtime DBs: leon_memory.db, leon_knowledge.db + -wal/-shm)
```

### Выявленные структурные артефакты
- **Резервные копии на диске (2, игнорируются `.gitignore`):** `core/model_router/ollama_client.py.bak` (1 162 B), `core/orchestrator/main.py.bak` (1 575 B).
- **Пустые не-`.gitkeep` файлы (3):** `core/__init__.py`, `core/conversation/__init__.py`, `core/orchestrator/__init__.py` (допустимые маркеры пакетов).
- **Лишние `.gitkeep` в уже заполненных каталогах (14 из 20):** `apps/desktop/`, `configs/`, `core/{conversation,model_router,orchestrator}/`, `model-lab/tokenizer/`, `modules/{agent,knowledge,memory,speech,vision}/`, `scripts/`, `tests/{integration,unit}/`.
- **Пустые заготовки (6 `.gitkeep` + 1 пустая папка):** `apps/web/`, `apps/mobile/`, `model-lab/{datasets,finetuning,pretraining,transformer}/`, `docs/research/`.
- **Состояние Git:** `1` коммит (`f7050d5`), `6` модифицированных файлов, `>185` неотслеживаемых файлов.

---

## 5. Implementation Status

| # | Модуль | Статус | Файлы / LOC | Тесты (passed) | Краткий вердикт |
| :- | :--- | :--- | :---: | :---: | :--- |
| 1 | **LEON Core & Orchestrator** | `VERIFIED` | 3 / 2 850 | 14 (unit) + E2E | Работает вживую; `main.py` монолитный (2 656 LOC), нет SSE streaming |
| 2 | **Conversation System** | `VERIFIED` | 2 / 382 | 8 (5 unit + 3 int) | Полностью работает, per-session locks, восстановление из SQLite |
| 3 | **Persistent Memory** | `VERIFIED` | 9 / 2 330 | 15 (13 unit + 2 int) | Полностью работает, миграции, согласие, защита от секретов |
| 4 | **Hybrid Model Router** | `VERIFIED` | 10 / 1 964 | 20 (18 unit + 1 int + 1 live) | Живой `Ollama + qwen3:8b` подтверждён; cloud проверен на моках; streaming не подключён в API |
| 5 | **Multilingual Language System** | `TESTED` | 7 / 1 185 | 38 (36 unit + 2 int) | Все 5 языков и code-switching протестированы; `uz` запланирован |
| 6 | **Knowledge Base & RAG** | `TESTED` | 12 / 2 247 | 12 (11 unit + 1 int) | PDF/TXT/MD, цитаты и защита от injection работают; default embeddings — CPU hashing |
| 7 | **Agent & Tools System** | `TESTED` | 16 / 2 809 | 10 (9 unit + 1 int) | Реальные инструменты, sandbox, approvals и kill-switch работают; planner эвристический; задачи в RAM |
| 8 | **Speech System** | `IN PROGRESS` | 12 / 1 806 | 15 (14 unit + 1 int) | `espeak-ng` TTS работает на 5 языках; `faster-whisper` и `piper` не установлены; живой микрофон не проверен |
| 9 | **Desktop Application** | `VERIFIED` | 13 / 2 758 | 11 (4 unit + 7 int) + E2E | Живой запуск на Wayland подтверждён; блокирующий UI-поток; нет экранов Stage 9–10 |
| 10 | **Vision Module** | `TESTED` | 9 / 1 436 | 9 (8 unit + 1 int) | Валидация/признаки/CV-контракты проверены; VLM только на моках (нет vision-модели в Ollama) |
| 11 | **Integrations System** | `TESTED` | 6 / 1 024 | 5 (4 unit + 1 int) | Все 4 типа адаптеров, права и лимиты проверены; нет YAML-реестра и UI |
| 12 | **Security & Reliability** | `TESTED` | 7 / 983 | 13 (8 sec + 5 rel) | Middleware, redaction, file guard, kill-switch, бэкапы/восстановление работают; права `data/` и `.env` требуют ужесточения |
| 13 | **Model Lab** | `IN PROGRESS` | 9 / 1 166 | 7 (unit + exp) | Выполнен только 1/10 (Tokenizer); 9 компонентов не начаты |
| 14 | **Web Application** | `SCAFFOLDED` | 0 / 0 | 0 | Только `.gitkeep` |
| 15 | **Mobile Application** | `SCAFFOLDED` | 0 / 0 | 0 | Только `.gitkeep` |

---

## 6. Detailed Module Audit

### 6.1 LEON Core (`core/orchestrator/main.py`, `core/config.py`)
- **Статус:** `VERIFIED`
- **Реализовано:** FastAPI v`1.0.0`, `61` HTTP-маршрут, `lifespan` с корректным закрытием всех ресурсов (`ModelRouter`, `MemoryService`, `KnowledgeService`, `VoiceSessionManager`, `VisionService`, `IntegrationManager`), DI через `Depends`, Pydantic v2 валидация, middleware `APIAccessControlMiddleware` и `RequestSizeLimitMiddleware`, валидация конфигурации в `core/config.py` (запрет LAN без `LEON_API_TOKEN >= 16` символов), глобальный фильтр `SecretRedactingFilter`.
- **Проблемы и долг:**
  - `core/orchestrator/main.py` — **2 656 строк** в одном файле (смешаны схемы, сериализаторы, 11 доменов маршрутов и `lifespan`). Необходимо разбить на `APIRouter`-модули (`routers/chat.py`, `memory.py`, `knowledge.py`, `agents.py`, `speech.py`, `vision.py`, `integrations.py`, `system.py`).
  - Отсутствует потоковый маршрут (`POST /api/v1/chat/stream` через SSE) при наличии `stream()` в `ModelRouter`.
  - Нет встроенного структурированного JSON-логирования (используется стандартный `logging`).
- **Тесты:** `tests/unit/test_config.py` (`3`), `tests/unit/test_orchestrator_api.py` (`11`) + сквозные тесты.

### 6.2 Conversation System (`core/conversation/manager.py`)
- **Статус:** `VERIFIED`
- **Реализовано:** создание/удаление сессий, явная ошибка `404` при неизвестном `session_id` (без скрытого пересоздания), `LEON_SYSTEM_PROMPT`, неразрушающий `build_messages()`, per-session `asyncio.Lock` (подтверждён тестом на 10 параллельных запросов), ограничение истории по числу сообщений и символам (`max_messages=20`, `max_context_chars=16000`), LRU-вытеснение (`max_sessions=1000`), прозрачная синхронизация с `MemoryService`.
- **Проблемы и долг:** прямая опциональная ссылка на `modules.memory` вместо абстрактного протокола в `core/`; оценка контекста идёт в символах, а не в точных токенах целевой модели.
- **Тесты:** `test_conversation_manager.py` (`5`), `test_conversation_api_integration.py` (`3`).

### 6.3 Memory System (`modules/memory/`)
- **Статус:** `VERIFIED`
- **Реализовано:** интерфейс `MemoryRepository`, реализация `SQLiteMemoryRepository` (WAL-режим, транзакции, foreign keys), 2 SQL-миграции (`001_initial_schema.sql`, `002_indexes_and_metadata.sql`) с `schema_migrations`, 4 раздельные сущности (Conversation History, User Preferences, Long-term Memory, Memory Metadata), пользовательское согласие (`allow_long_term_memory`, `allow_auto_extraction`, `require_explicit_confirmation`), отбор кандидатов (`selector.py`), блокировка и редактирование секретов (`modules/memory/security.py`), восстановление после перезапуска.
- **Проблемы и долг:** живой файл `data/leon_memory.db` создаётся с системным `umask` (`0644`), а каталог `data/` имеет `0777` — нужно принудительно выставлять `0700`/`0600` при инициализации репозитория; поиск по долговременной памяти — `LIKE`/подстрочный SQLite без FTS5/векторного ранжирования.
- **Тесты:** `test_memory_migrations.py` (`4`), `test_memory_repository.py` (`5`), `test_memory_service.py` (`4`), `test_persistent_memory_integration.py` (`2`).

### 6.4 Model Router (`core/model_router/`)
- **Статус:** `VERIFIED` (локальный Ollama/Qwen 3 8B) / `TESTED` (облачные адаптеры на моках)
- **Реализовано:** контракт `AIProvider` (`generate`, `stream`, `health`, `model_available`, `aclose`), `OllamaProvider` с `asyncio.Semaphore(1)` для защиты 6 GB VRAM, `CloudProviderBase` + `OpenAICompatibleProvider`, конфигурация `configs/models.yaml`, нормализованный `ModelResponse`/`ModelUsage`, `fallback_chain` (по умолчанию пустая — без скрытых платных вызовов), переключение моделей, обработка пустых ответов `qwen3:8b` (`thinking`).
- **Проблемы и долг:** облачные провайдеры (OpenAI/OpenRouter) реализованы и проверены на моках, но не проверялись на живых API (ограничение — без платных вызовов); `stream()` реализован в провайдерах/роутере, но не подключён к FastAPI и Desktop.
- **Тесты:** `test_ollama_client.py` (`5`), `test_model_router.py` (`8`), `test_model_router_providers.py` (`5`), `test_hybrid_router_api_integration.py` (`1`), `test_ollama_integration.py` (`1 live PASS`).

### 6.5 Language System (`core/language/`)
- **Статус:** `TESTED`
- **Реализовано:** реальная детекция для всех 5 языков (`ru`, `kk`, `en`, `ko`, `zh`) на базе `lingua-language-detector 2.2.0` + эвристик скриптов (казахская кириллица, хангыль, иероглифы, code-switching с техтерминами `ru+en`), реестр `configs/languages.yaml` (включая зарезервированный `uz`), глобальная и сессионная фиксация языка (входящее сообщение не перезаписывает явно закреплённый язык), сохранение контекста при смене языка, генерация языковых инструкций (`prompt_builder.py`).
- **Ограничения:** на очень коротких неоднозначных фразах (`"ок"`, `"да"`, `"123"`) детектор корректно опирается на предыдущий язык сессии; фактическое стилистическое качество генерации `qwen3:8b` на казахском (`kk`) не проверялось отдельным человеческим/LLM-бенчмарком.
- **Тесты:** `test_language_subsystem.py` (`36`), `test_multilingual_api_integration.py` (`2`), `Scenario 2` E2E.

### 6.6 Knowledge & RAG (`modules/knowledge/`)
- **Статус:** `TESTED`
- **Реализовано:** загрузчики `PDF` (`pypdf`), `TXT`, `Markdown` (`CompositeDocumentLoader`), проверка типа/размера/пустых/битых/дублирующихся файлов, чанкинг с перекрытием и сохранением страниц/секций, `SQLiteVectorStore`, косинусный поиск, переиндексация, удаление, `RAGPipeline` с обязательным указанием источников и страниц, проверка отсутствия выдуманных ссылок (`validate_answer_citations`), защита от prompt injection.
- **Проблемы и долг:**
  - Провайдер эмбеддингов по умолчанию — `LocalMultilingualEmbeddingProvider` (`leon-multilingual-hash-384`), использующий детерминированное хеширование слов/морфем/n-грамм. Это обеспечивает 0 MB VRAM и быструю работу на 5 языках, но **не является настоящим нейросетевым семантическим эмбеддингом** (слабее на синонимах и кросс-язычном поиске «вопрос на `en` -> книга на `ru`»). `OllamaEmbeddingProvider` реализован, но модель эмбеддингов (`bge-m3` / `nomic-embed-text`) в Ollama не загружена.
  - Нет загрузчика `DOCX` (архитектура позволяет добавить).
  - Поиск в `SQLiteVectorStore` выполняет полный линейный скан чанков в Python — нормально для тысяч чанков, но потребует индекса (`sqlite-vec` / `FAISS` / `pgvector`) на сотнях книг.
- **Тесты:** `test_knowledge_loaders_and_chunker.py` (`5`), `test_knowledge_rag_and_security.py` (`6`), `test_knowledge_api_integration.py` (`1`), `Scenario 3` E2E.

### 6.7 Agent & Tools System (`modules/agent/`)
- **Статус:** `TESTED`
- **Реализовано:** все 8 компонентов (`AgentOrchestrator`, `TaskPlanner`, `ToolRegistry`, `ToolExecutor`, `PermissionManager`, `ExecutionHistory`, `TaskStateManager`, `WorkspaceGuard`), 4 агента (`research`, `coding`, `file`, `system`) с **реальными исполняемыми инструментами** (поиск/чтение/создание/редактирование файлов в песочнице, AST-проверка синтаксиса, поиск и отчёты по Knowledge Base, диагностика ОС через `argv` без `shell=True`), жёсткий чёрный список опасных инструментов, явное подтверждение (`awaiting_approval` -> `approve`/`deny`), отмена задач, таймауты, ретраи, fallback, защита от prompt injection и аварийный **Kill Switch** (`disable`/`enable`).
- **Проблемы и долг:**
  - `TaskPlanner` использует детерминированную маршрутизацию по ключевым словам или явные шаги; автономного LLM-планирования сложных свободных задач нет.
  - `TaskStateManager`, `ExecutionHistory` и `PermissionManager` хранятся **только в памяти** — при перезапуске LEON Core история задач и аудита агентов теряется.
- **Тесты:** `test_agent_engine_and_security.py` (`5`), `test_specialized_agents.py` (`4`), `test_agent_api_integration.py` (`1`), `Scenarios 4 & 5` E2E, `test_agent_emergency_kill_switch`.

### 6.8 Speech System (`modules/speech/`)
- **Статус:** `IN PROGRESS`
- **Реализовано и реально проверено:** `EspeakNGTTSEngine` — **живой синтез WAV (`RIFF`) на всех 5 языках (`ru`, `kk`, `en`, `ko`, `zh`)** через системный `/usr/bin/espeak-ng`; `AudioValidator` (тишина, короткие/длинные клипы, клиппинг/плохое качество); `TranscriptWakeWordDetector` («Леон», `Leon`, `레온`, `莱昂`); `SpeechMemoryGuard` (защита 6 GB VRAM); `VoiceSessionManager` (сессии, прерывание, рестарт после ошибки); `SpeechLanguageBridge`.
- **Реализовано, но НЕ подтверждено на реальном оборудовании/весах:**
  - `FasterWhisperSTTEngine` — адаптер написан и проверен на моках, но пакет `faster-whisper` не установлен в `.venv`.
  - `PiperTTSEngine` — адаптер написан, но бинарник `piper` и голосовые модели не установлены.
  - `PipeWireAudioInput` / `PipeWireAudioOutput` (`pw-record`/`pw-play`) — утилиты есть в системе, но реальная запись голоса с физического микрофона и прослушивание вживую не выполнялись.
- **Тесты:** `test_speech_components.py` (`11`, включая 5 реальных аудиотестов `espeak-ng`), `test_voice_session_manager.py` (`3`), `test_speech_api_integration.py` (`1`), `Scenario 6` E2E.

### 6.9 Desktop Application (`apps/desktop/`)
- **Статус:** `VERIFIED` (основные 15 функций Stage 8, подтверждён живой запуск в Fedora 45 GNOME Wayland + подключение к Core API)
- **Реализовано:** нативное Qt 6 приложение (`PySide6-Essentials 6.12.1`), чистый `LeonAPIClient` (`httpx`), 0 импортов backend-логики (проверено AST-тестом), тёмная (`Obsidian & Amber`) и светлая (`Alabaster & Slate`) темы, 6 экранов (`HomeView`, `ChatView`, `KnowledgeView`, `AgentsView`, `MemoryView`, `SettingsView`), плавные анимации, индикатор модели/подключения, баннер ошибок, сохранение клиентских настроек (`~/.config/leon/desktop_settings.json`).
- **Проблемы и долг:**
  - **Синхронный I/O в GUI-потоке:** все вызовы `self.api.*` выполняются синхронно в главном потоке Qt — при долгой генерации Qwen 3 8B (10–60 с) интерфейс будет подвисать до получения ответа. Нужен `QThreadPool`/`QRunnable` + индикатор загрузки и стриминг токенов.
  - **Отсутствуют UI-экраны функций этапов 9–10:** нет вкладки/панели для загрузки изображений (Vision), управления интеграциями, создания/восстановления бэкапов и кнопки Kill Switch агентов.
  - `LeonAPIClient` пока не передаёт заголовок `Authorization: Bearer` / `X-LEON-API-Key` на случай включения токен-авторизации.
- **Тесты:** `test_desktop_client_and_settings.py` (`4`), `test_desktop_app_integration.py` (`7`), `Scenarios 1, 3, 4, 6, 7` E2E.

### 6.10 Vision & Integrations (`modules/vision/`, `modules/integrations/`)
- **Статус:** `TESTED`
- **Vision — реализовано и проверено:** `ImageLoader` (реальная валидация бинарных `PNG`/`JPEG`/`WEBP`, защита от decompression-бомб, битых/усечённых файлов и неподдерживаемых форматов), `LocalImageFeatureExtractor` (0-VRAM палитра, яркость, контраст, ориентация), `VisionResourceGuard`, безопасная обёртка визуального контекста для чата (`POST /api/v1/vision/chat`), будущие CV-контракты (`VideoSource`, `CameraStreamSource`, `CameraPermissionPolicy` с `default-deny`, `ObjectDetector`, `ObjectTracker`, `CVPipeline`).
- **Vision — не подтверждено вживую:** `OllamaVisionProvider` проверен только с `httpx.MockTransport`, так как vision-модель (`qwen2.5vl:7b`) не установлена в локальном Ollama.
- **Integrations — реализовано и проверено:** унифицированный контракт `Integration`, 4 адаптера (`HTTPAPIIntegration`, `ExternalServiceIntegration`, `LocalAppIntegration`, `DeviceIntegration` с `default-deny`), `IntegrationManager` (права, валидация, sliding-window rate limit, concurrency limit, таймаут, лимит размера ответа, `health_check_all`).
- **Integrations — отсутствует:** декларативная загрузка интеграций из `configs/integrations.yaml` и UI-управление в Desktop.
- **Тесты:** `test_vision_module.py` (`8`), `test_integrations_module.py` (`4`), `test_vision_and_integrations_api.py` (`1`).

### 6.11 Model Lab (`model-lab/`)
- **Статус:** `IN PROGRESS` (`1` из `10` направлений завершено)
- **Реально выполнено и задокументировано:**
  - Инфраструктура `lab_utils/` (`MemoryBudgetGuard`, `ResourceTracker` с замерами RSS, `tracemalloc`, `nvidia-smi` VRAM и времени; `save_experiment_artifacts` с SHA-256).
  - **Компонент 1 — Tokenizer:** `BaseTokenizer`, `CharTokenizer`, `ByteBPETokenizer` (lossless UTF-8, 0% OOV на 5 языках и коде), реальный эксперимент `01_tokenizer` (`experiments/01_tokenizer/{config,results}.json`), `7` unit-тестов и 7-раздельный отчёт `model-lab/docs/01_tokenizer.md`.
- **Пустые заготовки / не начато (`9` из `10`):** Text Preprocessing, Embeddings, Attention, Transformer (`model-lab/transformer/.gitkeep`), Training Pipeline, Dataset Preparation (`model-lab/datasets/.gitkeep`), Pretraining (`model-lab/pretraining/.gitkeep`), Fine-tuning (`model-lab/finetuning/.gitkeep`), Evaluation.

---

## 7. Existing Features

Что **реально работает и подтверждено исполнением** на текущий момент:
- Запуск FastAPI Core API (`v1.0.0`, 61 маршрут) и реальная связь с локальным `Ollama 0.40.26` и `qwen3:8b`.
- Многосессионные диалоги с сохранением в SQLite, восстановлением после перезапуска и защитой от гонок при одновременных запросах.
- Пользовательская долговременная память (CRUD, поиск, настройки согласия, блокировка и редактирование секретов).
- Автоопределение и фиксация 5 языков (`ru`, `kk`, `en`, `ko`, `zh`), смена языка с сохранением контекста.
- Загрузка PDF/TXT/MD документов, индексация, поиск, RAG-ответы с верифицированными ссылками и страницами, защита от prompt injection.
- Реальное выполнение задач 4 агентами (Research, Coding, File, System) в песочнице с подтверждением write-действий, отменой и аварийным Kill Switch.
- Живой офлайн-синтез речи (`espeak-ng`) на всех 5 языках, валидация WAV, детекция wake word «Леон».
- Нативное Wayland Desktop-приложение (`PySide6`) с тёмной/светлой темой, чатом, историей, документами, источниками, агентами, памятью, настройками и базовыми голосовыми кнопками.
- Валидация изображений `PNG`/`JPEG`/`WEBP`, 0-VRAM извлечение признаков, передача визуального контекста в чат, `default-deny` защита камер и CV-пайплайн.
- Унифицированная система интеграций с контролем прав, лимитов скорости/параллельности/размера и таймаутов.
- Защита от LAN-открытия без токена, лимит тела HTTP-запросов, `SafeLocalFileGuard` с защитой от symlink-атак, редактирование секретов в логах, онлайн-бэкапы SQLite с SHA-256 и атомарное восстановление после порчи БД.
- Исследовательский `ByteBPETokenizer` и сравнительный эксперимент `01_tokenizer` в `model-lab/`.

---

## 8. Missing Features

Чего **нет** или что существует только в виде заготовок/адаптеров без живого рантайма:
1. **Живой STT (`faster-whisper`) и нейросетевой TTS (`piper`)** — пакеты/веса не установлены; живой микрофонный цикл не тестировался на реальном голосе.
2. **Живая Vision-модель (VLM) в Ollama** — `qwen2.5vl:7b` не установлена; анализ изображений реальной VLM не проверен.
3. **Нейросетевые многоязычные эмбеддинги для RAG** — по умолчанию работает CPU feature-hashing; нет загруженной dense embedding-модели (например, `bge-m3` / `multilingual-e5`) и нет `DOCX`-загрузчика.
4. **Потоковая генерация (SSE/WebSocket streaming)** в FastAPI и асинхронные фоновые воркеры (`QThreadPool`) в Desktop GUI.
5. **UI-экраны в Desktop для этапов 9–10:** Vision, Integrations, Backup/Restore, Agent Kill Switch, ввод API-токена.
6. **Персистентность задач агентов и LLM-планировщик** — история и состояние задач агентов исчезают при перезапуске; планировщик работает по эвристикам.
7. **Model Lab компоненты 2–10** (Preprocessing, Embeddings, Attention, Transformer, Training Pipeline, Datasets, Pretraining, Fine-tuning, Evaluation).
8. **Web Application (`apps/web/`)** и **Mobile Application (`apps/mobile/`)**.
9. **CI/CD и автоматический аудит CVE (`pip-audit`)**, пер-IP HTTP rate limiting, опциональное шифрование SQLite at-rest.

---

## 9. Test Results

Все проверки выполнены повторно в ходе данного аудита (2026-12-30) в `.venv` (`Python 3.13.18`):

| Проверка | Команда | Результат |
| :--- | :--- | :--- |
| **Компиляция Python** | `py_compile.compile(...)` по всем `.py` (`core/`, `modules/`, `apps/`, `scripts/`, `tests/`, `model-lab/`) | **PASS** — `153 / 153` файлов |
| **Проверка зависимостей** | `.venv/bin/pip check` | **PASS** — `No broken requirements found.` |
| **Проверка импортов** | `importlib.import_module(...)` по всем 16 корневым пакетам | **PASS** — `16 / 16` пакетов |
| **LEON Core / Modules / Desktop / Security / Reliability / E2E** | `QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v --tb=short` | **PASS** — **`174 passed, 1 skipped`** (`9.69s`) |
| **Live Ollama + Qwen 3 8B** | `LEON_RUN_INTEGRATION=1 QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v tests/integration/test_ollama_integration.py` | **PASS** — **`1 passed`** (`0.18s`) |
| **Model Lab (Tokenizer)** | `.venv/bin/pytest -c model-lab/pytest.ini model-lab/tests -v` | **PASS** — **`7 passed`** (`5.94s`) |
| **ИТОГО** | `33` тестовых файла | **`182 passed, 0 failed`** |

### Разбивка тестов по категориям
- **Unit (LEON):** `139` тестов (`test_language_subsystem`: 36, `test_orchestrator_api`: 11, `test_speech_components`: 11, `test_model_router`: 8, `test_vision_module`: 8, `test_knowledge_rag_and_security`: 6, `test_conversation_manager`: 5, `test_knowledge_loaders_and_chunker`: 5, `test_memory_repository`: 5, `test_model_router_providers`: 5, `test_ollama_client`: 5, `test_agent_engine_and_security`: 5, `test_desktop_client_and_settings`: 4, `test_integrations_module`: 4, `test_memory_migrations`: 4, `test_memory_service`: 4, `test_specialized_agents`: 4, `test_config`: 3, `test_voice_session_manager`: 3).
- **Integration (LEON):** `20` тестов (`test_desktop_app_integration`: 7, `test_conversation_api_integration`: 3, `test_multilingual_api_integration`: 2, `test_persistent_memory_integration`: 2, `test_agent_api_integration`: 1, `test_hybrid_router_api_integration`: 1, `test_knowledge_api_integration`: 1, `test_speech_api_integration`: 1, `test_vision_and_integrations_api`: 1, `test_ollama_integration` live: 1).
- **Security:** `8` тестов (`tests/security/test_security_controls.py`).
- **Reliability:** `5` тестов (`tests/reliability/test_reliability_and_recovery.py`).
- **End-to-End (Release 1.0 Scenarios 1–7):** `6` тестовых функций (`tests/e2e/test_release_1_0_scenarios.py`).
- **Model Lab:** `7` тестов (`model-lab/tests/test_01_tokenizer.py`).
- **Что НЕ покрыто живыми тестами (причины):**
  - Облачные AI-провайдеры (OpenAI/OpenRouter) — запрещены платные внешние вызовы без разрешения.
  - Живой VLM (`qwen2.5vl:7b`) — модель не загружена в Ollama.
  - Живой STT (`faster-whisper`), `piper` TTS и физический микрофон — пакеты не установлены, аппаратная речь не подавалась.

---

## 10. Architecture Review

Фактический граф межмодульных зависимостей (построен AST-анализом):
- `core.orchestrator` -> все модули `core.*` и `modules.*` (единая точка композиции).
- `core.conversation` -> `modules.memory` (опциональная персистентность).
- `core.language` -> `core.config`, `modules.memory` (хранение языкового предпочтения).
- `core.model_router` -> `core.config`.
- `modules.speech` -> `core.language` (`SpeechLanguageBridge`).
- `modules.memory`, `modules.knowledge`, `modules.agent`, `modules.vision`, `modules.integrations`, `apps.desktop`, `model-lab` — **полностью изолированы**, `CYCLES: NONE`.

### Ответы на 9 архитектурных вопросов

1. **Можно ли расширять LEON без переписывания ядра?** — **Да**, новые домены добавляются как модули в `modules/` и регистрируются в `lifespan` + DI. Однако перед дальнейшим расширением нужно разбить `core/orchestrator/main.py` на `APIRouter`-ы.
2. **Можно ли заменить Ollama другим AI Provider?** — **Да**, оркестратор работает строго через `ModelRouter` и контракт `AIProvider`.
3. **Можно ли заменить базу данных (SQLite -> PostgreSQL)?** — **Да для Memory** (есть абстрактный `MemoryRepository`) и **Да для Knowledge** (есть протокол `VectorStore`). Для полного перехода потребуется реализовать `PostgresMemoryRepository` и `PgVectorStore` плюс адаптер резервного копирования (`pg_dump`).
4. **Можно ли подключить новые агенты?** — **Да**, через `AgentProfile` + регистрацию инструментов в `ToolRegistry`.
5. **Можно ли расширить список языков?** — **Да**, правкой `configs/languages.yaml` (как заготовлен `uz`) + проверкой детектора.
6. **Можно ли заменить STT/TTS?** — **Да**, через протоколы `STTEngine` и `TTSEngine` (`HybridTTSEngine`).
7. **Есть ли циклические зависимости?** — **Нет (`CYCLES: NONE`)**.
8. **Есть ли тесная связь между независимыми модулями?** — Минимальная: `core.conversation` и `core.language` напрямую импортируют `modules.memory`, а `modules.speech` импортирует `core.language`. Для строгой Dependency Inversion стоит ввести тонкие `Protocol`-интерфейсы.
9. **Какие архитектурные решения нужно пересмотреть?**
   - Разделение монолитного `core/orchestrator/main.py` (2 656 LOC) на доменные `APIRouter`-ы.
   - Вынос общего аппаратного монитора RAM/VRAM (`core/hardware.py`) и единого движка детекции секретов/prompt-injection (сейчас продублированы в 2–5 файлах).
   - Перевод `apps/desktop/` на асинхронный `QThreadPool` + SSE-стриминг.
   - Персистентность задач агентов в SQLite.

---

## 11. Security Review

| Проверка | Статус | Детали и выявленные риски |
| :--- | :--- | :--- |
| **Секреты в Git** | **OK** | Скан 156 не-тестовых файлов: `0` ключей (`sk-`, `ghp_`, `AKIA`, `AIza`, приватных ключей). `.env`, `secrets/`, `*.db`, `*.bak` в `.gitignore`. |
| **Права `.env` и `data/`** | **RISK (P0)** | Фактические права на диске: `.env` = `-rw-r--r--` (`0644`), `data/` = `drwxrwxrwx` (`0777`!), `data/leon_*.db` = `0644`. В отличие от бэкапов (`0700`/`0600`), живые БД и `.env` читаемы/доступны шире необходимого. |
| **Контроль доступа API** | **OK** | По умолчанию только loopback (`403` для LAN); LAN требует `LEON_ALLOW_LAN=true` и `LEON_API_TOKEN >= 16` символов (`hmac.compare_digest`). |
| **Выполнение shell** | **OK** | Статический скан: `0` вызовов `shell=True`, `eval`, `exec`, `pickle`, небезопасного `yaml.load`. Системный агент использует фиксированные `argv`. |
| **Path Traversal & Symlinks** | **OK** | `WorkspaceGuard` в агентах и `SafeLocalFileGuard` в Knowledge/Vision API разрешают симлинки и блокируют `/etc`, `/proc`, `.ssh`, `.env`, `*.key`, `*.pem` (`403`). |
| **SQL Injection** | **OK** | Все SQL-запросы параметризованы (`?`). |
| **Prompt Injection** | **HARDENED** | Разделители недоверенных данных, очистка тегов и флаги инъекции в Knowledge, Agent, Vision OCR и Integrations. Риск остаётся вероятностным на уровне LLM. |
| **Лимиты и таймауты** | **OK** | `RequestSizeLimitMiddleware` (`16 MB` -> `413`), лимиты PDF/изображений (`413`/`415`), таймауты на всех клиентах (`504`), rate/concurrency-лимиты интеграций (`429`). Нет HTTP per-IP rate limiting (P2 перед LAN). |
| **Логирование** | **OK** | Глобальный `SecretRedactingFilter` очищает ключи, токены, пароли и URI с учётными данными. |
| **Резервное копирование** | **OK** | Онлайн `sqlite3.Connection.backup()`, SHA-256 манифест, проверка целостности, карантин битой БД и атомарный `os.replace`. |
| **Уязвимости зависимостей** | **PARTIAL** | `pip check` чист, пакеты актуальные; автоматический CVE-сканер (`pip-audit`) отсутствует (P2). |

---

## 12. Performance Review

Оценка под реальное оборудование: **Intel Core i7-12700H · 16 GB RAM (`5.1 GB` свободно) · RTX 4050 Laptop 6 GB VRAM (`5.8 GB` свободно)**.

### Матрица потребления ресурсов и конфликтов GPU

| Модуль / Операция | RAM | VRAM | Риск конфликта с `qwen3:8b` | Рекомендация |
| :--- | :---: | :---: | :--- | :--- |
| **Ollama `qwen3:8b` (Q4_K_M)** | ~0.5–1 GB | **~5.2 GB** | Базовая нагрузка GPU (занимает ~88% VRAM) | Строго `max_concurrent_local_requests = 1` (уже реализовано) |
| **Ollama Vision `qwen2.5vl:7b`** | ~1 GB | **~4.5–5.5 GB** | **КРИТИЧЕСКИЙ** — не поместится одновременно с `qwen3:8b` в 6 GB VRAM | Выгружать `qwen3:8b` (`keep_alive: 0`) перед VLM или использовать облако / 3B VLM |
| **`faster-whisper` (`small` CPU `int8`)** | ~0.9 GB | `0 MB` | Безопасно при CPU `int8` (уже дефолт в `stt.py`) | Не переводить на GPU при загруженном `qwen3:8b` |
| **Нейросетевые Embeddings (`bge-m3` / `e5-small`)** | ~0.5–1.2 GB | `0 MB` (CPU) | Безопасно на CPU; на GPU вызовет VRAM OOM | Запускать строго на CPU (`device="cpu"`) |
| **Desktop (`PySide6-Essentials`)** | ~60–90 MB | < 30 MB | Минимальный | Вынести HTTP-вызовы в `QThreadPool`, чтобы не блокировать UI |
| **SQLite Vector Search (Python scan)** | Малый (< 50 MB) | `0 MB` | Нет | Линейно замедляется после > 20–50 тыс. чанков -> перейти на `sqlite-vec`/индекс |
| **Model Lab (Tokenizer / будущий Mini-Transformer)** | ~21 MB (Tokenizer); до 2–3 GB (Transformer) | `0 MB` / до 3 GB | Не запускать GPU-тренировку параллельно с `qwen3:8b` | Соблюдать `MemoryBudgetGuard` (`max_vram_used_mb=4800`) |

### Разделение: локально vs облако
- **Оптимально локально:** диалоги (`qwen3:8b`), SQLite Memory, Knowledge RAG + CPU embeddings, `espeak-ng`/`piper` TTS, `faster-whisper small` на CPU `int8`, безопасные агенты, учебные эксперименты Model Lab.
- **Лучше выносить в облако (по явному выбору):** сложный мультимодальный анализ изображений высокого разрешения, задачи с длинным контекстом (`> 16k` токенов) и тяжёлое многошаговое агентное планирование на крупных моделях.

---

## 13. Technical Debt

1. **Монолитный `core/orchestrator/main.py` (2 656 LOC, 61 маршрут)** — затрудняет навигацию, ревью и точечное тестирование.
2. **Дублирование утилит в 2–5 местах:**
   - Мониторинг `/proc/meminfo` и `nvidia-smi` продублирован в `modules/knowledge/hardware.py`, `modules/speech/hardware.py`, `modules/vision/resource_guard.py`, `modules/agent/tools/system_tools.py`, `model-lab/lab_utils/resources.py`.
   - Regex-правила prompt injection продублированы в `core/security/prompt_guard.py`, `modules/knowledge/security.py`, `modules/agent/security.py`, `modules/vision/service.py`.
   - Regex-правила секретов продублированы в `modules/memory/security.py` и `core/security/logging_filter.py`.
3. **Синхронный GUI в `apps/desktop/`** — блокировка Qt-интерфейса на время генерации ответа модели и отсутствие UI для Vision, Integrations, Backups и Kill Switch.
4. **Отсутствие персистентности задач агентов** — `TaskStateManager` и `ExecutionHistory` хранятся в памяти процесса.
5. **Права файловой системы** — `data/` (`0777`), `data/*.db` (`0644`), `.env` (`0644`).
6. **Незафиксированный Git + остаточные `.bak` и лишние `.gitkeep`** — весь цикл этапов 0–11 находится в незакоммиченном состоянии; `14` лишних `.gitkeep` и `2` `.bak`-файла лежат в дереве.
7. **Предупреждение `StarletteDeprecationWarning`** в `fastapi/testclient.py` (внешняя зависимость Starlette/httpx).
8. **Вся история в `docs/PROJECT_AUDIT.md` + `docs/SECURITY_AND_RELIABILITY_AUDIT.md`** — документация полная, но при дальнейшем росте стоит синхронизировать `docs/API.md` напрямую с OpenAPI-схемой.

---

## 14. Project Completion Estimate

### Методика расчёта
Каждый из 15 функциональных модулей полной архитектуры LEON получил экспертный вес (сумма весов = `100%`) и долю выполненных функциональных требований (подтверждённых реальным кодом и тестами, без учёта пустых папок или непроверенных заглушек).

$$\text{Completion} = \sum_{i=1}^{15} w_i \cdot c_i$$

| # | Модуль | Статус | Вес $w_i$ | Выполнение $c_i$ | Вклад ($w_i \cdot c_i$) | Обоснование оценки $c_i$ |
| :- | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | LEON Core & Orchestrator | `VERIFIED` | 10% | 90% | 9.0% | 61 маршрут и lifespan работают; -10% за монолитный `main.py` и отсутствие SSE streaming |
| 2 | Conversation System | `VERIFIED` | 7% | 100% | 7.0% | Все требования выполнены и проверены вживую |
| 3 | Persistent Memory | `VERIFIED` | 8% | 100% | 8.0% | SQLite, миграции, CRUD, согласие, защита секретов и восстановление работают |
| 4 | Hybrid Model Router | `VERIFIED` | 8% | 94% | 7.5% | Живой Ollama/Qwen + fallback/конфиг; -6% за неподключённый в API streaming и непроверенные живые cloud API |
| 5 | Multilingual Language System | `TESTED` | 7% | 93% | 6.5% | 5 языков, смена, фиксация, code-switching; -7% за отсутствие live-бенчмарка качества `qwen3:8b` на `kk/ko/zh` |
| 6 | Knowledge Base & RAG | `TESTED` | 8% | 81% | 6.5% | PDF/TXT/MD, цитаты, security; -19% за lexical hashing вместо нейросетевых dense embeddings и отсутствие DOCX |
| 7 | Agent & Tools System | `TESTED` | 8% | 81% | 6.5% | 4 агента, sandbox, approvals, kill-switch; -19% за эвристический planner и отсутствие SQLite-персистентности задач |
| 8 | Speech System | `IN PROGRESS` | 7% | 64% | 4.5% | Реальный `espeak-ng` на 5 языках + wake word + валидация; -36% за неустановленные `faster-whisper`/`piper` и непроверенный живой микрофон |
| 9 | Desktop Application | `VERIFIED` | 8% | 81% | 6.5% | Живой Wayland GUI и 15 функций Stage 8; -19% за синхронный UI-поток и отсутствие экранов Stage 9–10 |
| 10 | Vision Module | `TESTED` | 6% | 75% | 4.5% | Валидация/признаки/CV-контракты; -25% за отсутствие живой VLM-модели в Ollama |
| 11 | Integrations System | `TESTED` | 5% | 90% | 4.5% | Все 4 типа адаптеров, права и лимиты; -10% за отсутствие YAML-конфига/UI |
| 12 | Security & Reliability | `TESTED` | 6% | 87% | 5.2% | Middleware, redaction, file guard, kill-switch, backup/restore; -13% за права `data/` (`0777`)/`.env` (`0644`) и отсутствие `pip-audit`/HTTP rate limit |
| 13 | Model Lab (10 компонентов) | `IN PROGRESS` | 6% | 10% | 0.6% | Выполнен `1/10` (Tokenizer); `9/10` не начаты |
| 14 | Web Application | `SCAFFOLDED` | 3% | 0% | 0.0% | Только `.gitkeep` |
| 15 | Mobile Application | `SCAFFOLDED` | 3% | 0% | 0.0% | Только `.gitkeep` |
| | **ИТОГО (полная платформа)** | | **100%** | — | **76.8%** | |
| | **ИТОГО (ядро Release 1.0, модули 1–12)** | | **88%** | — | **86.6%** | `76.2 / 88.0 = 86.59%` |

---

## 15. Updated Development Roadmap

### P0 — Критические задачи (до тега и повседневной эксплуатации v1.0)

| Задача | Описание | Зависимости | Оценка | Файлы / модули | Критерии готовности и тесты |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **P0-1. Фиксация Release 1.0 в Git и права файлов** | Привести права `.env` (`0600`), `data/` (`0700`) и `data/*.db` (`0600`) к безопасным, добавить автоматический `chmod` при создании SQLite-файлов, зафиксировать релизный коммит `v1.0.0`. | Разрешение пользователя на commit | 1–2 ч | `modules/memory/sqlite_repository.py`, `modules/knowledge/vector_store.py`, `.env` | Права `0700`/`0600` проверяются unit-тестом; `git status` чист. |
| **P0-2. Асинхронные воркеры в Desktop GUI** | Вынести все HTTP-запросы в `apps/desktop/widgets/` из главного потока Qt в `QThreadPool`/`QRunnable` с индикатором прогресса и возможностью отмены. | — | 1–2 дня | `apps/desktop/main_window.py`, `apps/desktop/widgets/*.py` | Окно не зависает при ответе 30s; offscreen Qt-тесты на неблокирующий вызов. |

### P1 — Обязательные функции полноценной v1.0–v1.1

| Задача | Описание | Зависимости | Оценка | Файлы / модули | Критерии готовности и тесты |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **P1-1. SSE-стриминг чата (Core + Desktop)** | Добавить `POST /api/v1/chat/stream` поверх `ModelRouter.stream()` и потоковый рендер токенов в `ChatView`. | P0-2 | 1–2 дня | `core/orchestrator/`, `apps/desktop/api_client.py`, `chat_view.py` | Токены появляются по мере генерации; интеграционный тест стриминга + обрыв соединения. |
| **P1-2. Реальный локальный STT (`faster-whisper`) + проверка микрофона** | Установить `faster-whisper` (`small`, CPU `int8`), провести реальные аудиотесты на 5 языках с физическим микрофоном PipeWire. | Согласие на загрузку весов | 1 день | `modules/speech/stt.py`, `requirements-speech.txt`, `tests/integration/` | Реальная запись речи распознаётся и передаётся в Core без переполнения VRAM. |
| **P1-3. Декомпозиция `core/orchestrator/main.py`** | Разбить 2 656 строк на доменные `APIRouter`-ы (`routers/{chat,memory,knowledge,agents,speech,vision,integrations,system}.py`) без изменения контрактов API. | P0-1 | 1–2 дня | `core/orchestrator/` | `main.py` < 250 строк; все `174+` существующих тестов проходят без правок. |
| **P1-4. Живая Vision-проверка и Desktop UI для Stage 9–10** | Добавить экраны/панели Vision, Integrations, Backups и Kill Switch в Desktop + поддержку `LEON_API_TOKEN`; проверить Vision на компактной локальной VLM (с VRAM-координацией). | P0-2 | 2–3 дня | `apps/desktop/widgets/`, `apps/desktop/api_client.py`, `modules/vision/` | Headless Qt-тесты новых экранов + тест выгрузки/координации VRAM. |

### P2 — Важные улучшения (v1.2)

| Задача | Описание | Зависимости | Оценка | Файлы / модули | Критерии готовности и тесты |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **P2-1. Нейросетевые CPU-эмбеддинги и DOCX для RAG** | Подключить локальную многоязычную dense-модель (например, `bge-m3` / `multilingual-e5-small` на CPU) + `DOCXDocumentLoader`. | — | 2–3 дня | `modules/knowledge/embeddings.py`, `loaders.py` | Кросс-язычный тест (`en` запрос -> `ru` документ) и тест DOCX. |
| **P2-2. Персистентность задач агентов и LLM-планировщик** | Сохранять задачи/историю аудита агентов в SQLite; добавить безопасный LLM-планировщик с валидацией шагов через существующий `ToolRegistry`. | P1-3 | 3–4 дня | `modules/agent/state.py`, `history.py`, `agents.py` | История задач переживает рестарт; запрещённые планы блокируются. |
| **P2-3. Устранение дублирования и DevSecOps (CI + `pip-audit`)** | Вынести общий `HardwareGuard` и `SecurityPatterns`, добавить `pip-audit`, HTTP per-IP rate limiting и GitHub Actions CI. | P1-3 | 1–2 дня | `core/security/`, `modules/*/hardware.py`, `.github/workflows/` | 0 дублирования hardware/regex; CI прогоняет `pytest` + `pip-audit`. |

### P3 — Долгосрочные направления (v2.0+)

| Задача | Описание | Зависимости | Оценка | Файлы / модули | Критерии готовности |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **P3-1. Завершение Model Lab (компоненты 2–10)** | Последовательная реализация Preprocessing, Embeddings, Attention, Transformer, Training, Datasets, Pretraining, Fine-tuning, Evaluation (с выбором `numpy` / `torch`). | Выбор бэкенда | 2–4 недели | `model-lab/` | Для каждого из 9 компонентов: код, unit-тесты, эксперимент, 7-раздельный отчёт. |
| **P3-2. Web (`apps/web/`) и Mobile (`apps/mobile/`) клиенты** | Тонкие клиенты поверх стабильного REST/SSE API (с обязательным TLS + `LEON_API_TOKEN`). | P1-1, P2-3 | 3–6 недель | `apps/web/`, `apps/mobile/` | Аутентифицированный доступ к чату, памяти, RAG и агентам. |
| **P3-3. PostgreSQL / `pgvector` и опциональное шифрование БД** | Альтернативные бэкенды хранения поверх существующих интерфейсов `MemoryRepository` и `VectorStore`. | — | 1–2 недели | `modules/memory/`, `modules/knowledge/` | Контрактные тесты проходят на обоих бэкендах. |

---

## 16. Immediate Next Actions

1. **Закрыть права локальных файлов:** выполнить `chmod 600 .env`, `chmod 700 data`, `chmod 600 data/*.db` и зафиксировать релизный коммит `v1.0.0` (после явного согласия владельца).
2. **Устранить зависание Desktop UI (P0-2):** перевести запросы `LeonAPIClient` в фоновые воркеры `QThreadPool` и добавить `POST /api/v1/chat/stream` (P1-1).
3. **Разбить `core/orchestrator/main.py` на `APIRouter`-ы (P1-3)** перед добавлением новых маршрутов.
4. **Довести Speech до живого STT (P1-2)** установкой `faster-whisper` (`small`, CPU `int8`) и реальным тестом микрофона.
5. **Определить приоритет следующего трека:** доводка Desktop/Core v1.1 (`P0–P1`) или продолжение `Model Lab` (компоненты 2–10).

---

## 17. Final Conclusion

Проект **LEON** находится в сильном, инженерно дисциплинированном состоянии: архитектурный фундамент (`modular monolith`, отсутствие циклов, независимость модулей, отделение GUI от AI-логики, защита безопасности и бэкапы) выстроен правильно и подтверждён **182 проходящими тестами** и живым запуском на **Fedora 45 GNOME Wayland с Ollama + Qwen 3 8B**.

Для перехода от **рабочего Release 1.0 (86.6% готовности ядра)** к **комфортной повседневной эксплуатации (v1.1)** требуется закрыть компактный набор задач (`P0–P1`, ~5–8 рабочих дней): фиксация в Git и прав `data/`/`.env`, неблокирующий асинхронный Desktop со стримингом, рефакторинг монолитного `main.py`, установка живого `faster-whisper` STT и добавление экранов Vision/Integrations/Backups в Desktop. Развитие `Model Lab` (компоненты 2–10), `apps/web/` и `apps/mobile/` органично ложится в долгосрочный цикл без необходимости переписывать ядро.
