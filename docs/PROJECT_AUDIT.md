# LEON — Технический аудит проекта (Stage 0)

**Дата аудита:** 2026-12-30  
**Рабочая директория:** `/home/leonkerim/LEON`  
**Репозиторий:** `https://github.com/leonkrm/LEON.git` (ветка `main`, HEAD `f7050d5`)  
**Статус:** Stage 0 — аудит завершён, изменения в код не вносились.

---

## 1. Текущее состояние

### 1.1. Структура проекта и Git
Репозиторий содержит 1 коммит (`f7050d5` — `chore: initialize LEON architecture`, 26 файлов: `README.md`, `.gitignore`, пустые шаблоны в `docs/architecture/` и `.gitkeep` в целевых каталогах).

Поверх первого коммита присутствуют **12 неотслеживаемых (untracked) файлов** — незакоммиченная первичная реализация ядра:
- Конфигурация и зависимости: `.env.example`, `requirements.txt`
- Пакет `core/`:
  - `core/__init__.py` (0 байт)
  - `core/conversation/__init__.py` (0 байт), `core/conversation/manager.py` (108 строк)
  - `core/model_router/__init__.py` (0 байт), `core/model_router/ollama_client.py` (89 строк), `core/model_router/router.py` (18 строк)
  - `core/orchestrator/__init__.py` (0 байт), `core/orchestrator/main.py` (72 строки)
- Резервные файлы (untracked):
  - `core/model_router/ollama_client.py.bak` (42 строки — более старая версия без `OllamaError` и обработки ошибок)
  - `core/orchestrator/main.py.bak` (72 строки — побайтово идентична текущему `core/orchestrator/main.py`)

Остальные каталоги (`apps/`, `modules/`, `model-lab/`, `configs/`, `scripts/`, `tests/`) содержат только `.gitkeep`. Каталоги `docs/decisions/` и `docs/research/` пусты (без `.gitkeep`), а все 4 файла в `docs/architecture/` (`AGENT.md`, `LEON_LLM.md`, `MEMORY.md`, `SYSTEM_ARCHITECTURE.md`) имеют размер 0 байт.

### 1.2. Окружение Python и зависимости
- Системный `/usr/bin/python3`: **Python 3.15.3**.
- Системный `/usr/bin/python3.13`: установлен.
- Виртуальное окружение `.venv`: создано на базе `/usr/bin/python3.13` (**Python 3.13.18**), `include-system-site-packages = false`.
- `requirements.txt` содержит 4 зависимости:
  - `fastapi>=0.115,<1.0` (установлена `0.170.3`)
  - `uvicorn[standard]>=0.34,<1.0` (установлена `0.58.0`)
  - `httpx>=0.28,<1.0` (установлена `0.29.0`)
  - `pydantic>=2.10,<3.0` (установлена `2.14.4`)
- Проверка `.venv/bin/pip check`: конфликтов и сломанных зависимостей нет.
- `python-dotenv` (`1.2.5`) установлен транзитивно (через `uvicorn[standard]`), но не указан в `requirements.txt` и не используется в коде.
- `pytest` и другие инструменты тестирования/линтинга не установлены.

### 1.3. Ollama и модель Qwen 3 8B
- CLI: `/usr/local/bin/ollama`, версия `0.40.26`.
- Сервис Ollama запущен и отвечает на `http://127.0.0.1:11434`:
  - `GET /api/version` -> `{"version":"0.40.26"}`
  - `GET /api/tags` / `ollama list` -> модель `qwen3:8b` установлена (`ID: 500a1f067a9f`, размер `5.2 GB`, параметры `8.2B`, квантизация `Q4_K_M`, `context_length: 40960`, `capabilities: ["completion", "tools", "thinking"]`).

---

## 2. Что работает

Подтверждено безопасными проверками (без модификации кода и без запуска фонового сервера):
1. **Синтаксис и байткод Python:** все 8 `.py` файлов в `core/` успешно проходят `py_compile` в `.venv` (Python 3.13.18).
2. **Зависимости `.venv`:** `pip check` проходит без ошибок; бинарники `.venv/bin/uvicorn` и `.venv/bin/fastapi` присутствуют.
3. **Импорты и структура пакетов:** корректно импортируются `core`, `core.conversation.manager`, `core.model_router.ollama_client`, `core.model_router.router`, `core.orchestrator.main`.
4. **Инициализация FastAPI-приложения:** объект `app` регистрирует маршруты `GET /`, `GET /health`, `POST /api/v1/chat`, а также `/openapi.json`, `/docs`, `/redoc`.
5. **Базовые HTTP-маршруты (ASGI in-process тест):**
   - `GET /` возвращает `200` и `{"name": "LEON", "version": "0.1.0", "status": "running"}`.
   - `GET /health` возвращает `200` и `{"leon_core": "running", "ollama": "connected"}`.
6. **Связь `OllamaClient` с локальным Ollama:** `OllamaClient().health()` возвращает `True`; модель `qwen3:8b` доступна в Ollama.
7. **Базовая логика `ConversationManager` (smoke-проверка в памяти):** создание сессии, добавление сообщения и получение списка сообщений с `LEON_SYSTEM_PROMPT` работают корректно.

---

## 3. Что не работает (или работает некорректно)

1. **`ConversationManager` полностью отключён от оркестратора:**
   - В `core/orchestrator/main.py` класс `ConversationManager` не импортируется и не используется.
   - Эндпоинт `POST /api/v1/chat` не поддерживает `session_id`, не хранит историю диалога и передаёт в `model_router.generate(...)` только одно сообщение пользователя `[{"role": "user", "content": request.message}]`.
   - **Системный промпт `LEON_SYSTEM_PROMPT` фактически не применяется** — модель отвечает без идентичности и правил LEON.
2. **`.env`-конфигурация не загружается и частично не используется:**
   - Файл `.env` отсутствует (есть только `.env.example`), а в коде нигде не вызывается `load_dotenv()` и не используется `pydantic-settings`. Даже при создании `.env` приложение будет его игнорировать при стандартном запуске `uvicorn` без `--env-file .env`.
   - Переменные `LEON_APP_NAME` и `LEON_ENV` из `.env.example` нигде в коде не читаются (в `main.py` значения захардкожены).
3. **Поле `ChatRequest.language` не работает (тихо игнорируется):**
   - В `core/orchestrator/main.py` (`ChatRequest.language: str = "auto"`) параметр принимается в API, но никуда не передаётся и никак не влияет на ответ.
4. **Несогласованная валидация пустых/пробельных сообщений:**
   - `ChatRequest.message` проверяет только `min_length=1`, пропуская строки из пробелов/переносов (`"   "`).
   - `ConversationManager.add_message()` отклоняет пустые строки после `.strip()` (`ValueError`). При подключении менеджера пробельный ввод вызовет не 422, а 502.
5. **Отсутствуют какие-либо тесты:**
   - В `tests/unit/` и `tests/integration/` нет ни одного тестового файла; `pytest` не установлен.

---

## 4. Архитектурные проблемы

1. **Инициализация на уровне импорта модуля (`core/orchestrator/main.py:13`):**
   - `model_router = ModelRouter()` создаётся при импорте `main.py`, а не в FastAPI `lifespan` или через Dependency Injection (`Depends`).
   - Ошибка в переменных окружения (например, нечисловой `OLLAMA_TIMEOUT`) ломает сам импорт приложения, а тестирование/мокирование роутера усложняется.
2. **Пересоздание `httpx.AsyncClient` на каждый запрос (`core/model_router/ollama_client.py:37,81`):**
   - Каждый вызов `chat()` и `health()` открывает и закрывает новый `httpx.AsyncClient`, теряя пул соединений и увеличивая накладные расходы.
3. **Слишком широкий перехват исключений и потеря диагностики (`core/orchestrator/main.py:67-71`):**
   - `except Exception as error` превращает любую внутреннюю ошибку (включая `ValueError`, `KeyError`, ошибки логики) в HTTP `502 Bad Gateway` с ответом вида `"Model request failed: <ExceptionName>"`.
   - При этом логирование (`logging`) в проекте отсутствует полностью — реальная причина ошибки (таймаут, неверный URL, модель не найдена) теряется.
   - В `OllamaClient.chat()` при `HTTPStatusError` отбрасывается тело ответа Ollama (где Ollama сообщает точную причину, например `model '...' not found`).
4. **Слабая типизация границы `ModelRouter` -> `Orchestrator`:**
   - `ModelRouter.generate()` возвращает нетипизированный `dict` с «магическими» ключами (`model`, `provider`, `content`) вместо Pydantic-модели или `dataclass`.
   - `ModelRouter` жёстко привязан к `OllamaClient` (нет протокола/интерфейса провайдера и провайдер-независимого исключения).
5. **Ограничения реализации `ConversationManager` (`core/conversation/manager.py`):**
   - Неограниченный рост словаря `self.sessions` в памяти (нет лимита числа сессий или TTL).
   - Нет защиты от конкурентных запросов к одной сессии (возможна гонка порядка сообщений при параллельных `POST /api/v1/chat`).
   - `get_or_create_session(session_id)` при неизвестном `session_id` молча создаёт новый UUID — это легко приводит к скрытой потере контекста, если клиент не проверяет возвращённый `session_id`.
   - Обрезка `conversation.messages[-self.max_messages:]` выполняется по количеству сообщений без учёта парности `user`/`assistant` (история может начинаться с ответа `assistant`) и без контроля длины в токенах.
   - `get_messages()` возвращает ссылки на внутренние словари сообщений (`*conversation.messages`), позволяя внешнему коду случайно мутировать историю.
   - `LEON_SYSTEM_PROMPT` содержит ведущий и завершающий переводы строк (`"""\n..."""` без `.strip()`).
6. **Неполная проверка здоровья (`/health`):**
   - `GET /health` проверяет только доступность `/api/version` у Ollama и всегда возвращает HTTP `200` (даже при `"ollama": "unavailable"`), не проверяя наличие настроенной модели (`OLLAMA_MODEL`, сейчас `qwen3:8b`) в `/api/tags`.
7. **Дублирование и мусор в рабочем дереве:**
   - Присутствуют `ollama_client.py.bak` (устаревший дубликат) и `main.py.bak` (полная копия `main.py`).
   - В `core/conversation/`, `core/model_router/`, `core/orchestrator/` остались лишние `.gitkeep` рядом с реальными модулями.
   - В файлах `router.py`, `main.py`, `main.py.bak`, `ollama_client.py.bak` отсутствует завершающий перевод строки (POSIX EOF newline).

---

## 5. Недостающие компоненты

Для стабильной базы перед Stage 1 не хватает:
1. **Централизованного слоя конфигурации** (`core/config.py` или аналогичного) с загрузкой `.env` и валидацией параметров.
2. **Интеграции сессий в API оркестратора** (`session_id` в `ChatRequest`/`ChatResponse`, опционально управление жизненным циклом сессии).
3. **Базового логирования** (структурированные или стандартные логи `logging` для оркестратора и `OllamaClient`).
4. **Тестовой базы и dev-инструментов:** `pytest`, `pytest-asyncio`, базовые unit-тесты в `tests/unit/` и интеграционный smoke-тест в `tests/integration/`.
5. **Правил `.gitignore` для резервных файлов** (`*.bak`, `*.orig`, `*~`).
6. **Инструкций запуска и разработки в `README.md`** (создание `.venv` на Python 3.13, установка зависимостей, настройка `.env`, запуск `uvicorn`, запуск тестов).
7. **Наполнения архитектурной документации** в `docs/architecture/` (сейчас все 4 файла пустые — допустимо заполнять поэтапно, начиная с `SYSTEM_ARCHITECTURE.md`).

---

## 6. Технические риски

1. **Режим размышлений (`thinking`) у `qwen3:8b`:**
   - По данным `/api/tags`, у установленной модели `qwen3:8b` активна возможность `"thinking"`.
   - При запросе `stream: False` без явного управления параметром `think` модель может тратить значительное время на скрытые рассуждения (риск таймаута) или возвращать пустой `message.content` (при непустом `message.thinking`).
   - Если `OllamaClient.chat()` вернёт пустую строку `""`, то после подключения `ConversationManager` вызов `add_message(sid, "assistant", "")` упадёт с `ValueError("Message content cannot be empty")`.
2. **Расхождение версий Python в системе и `.venv`:**
   - Системный `python3` — **3.15.3**, тогда как `.venv` собран на **3.13.18**. Любой запуск команд вне активированного `.venv` (или через `python3` вместо `.venv/bin/python`) приведёт к ошибкам импорта или несовместимости пакетов.
3. **Риск коммита `.bak`-файлов и незакоммиченного кода ядра:**
   - `.gitignore` не исключает `*.bak`; при `git add .` резервные копии попадут в историю Git.
   - Весь текущий рабочий код ядра находится в состоянии untracked — при случайном `git clean` он будет потерян.
4. **Неограниченный рост памяти в `ConversationManager`:**
   - При долгой работе сервиса без лимита/TTL сессий память будет расти линейно от числа сессий.
5. **Отсутствие тестов перед началом Stage 1:**
   - Без базовых unit-тестов любые изменения в роутере, промпте или оркестраторе будут проверяться только вручную.

---

## 7. Рекомендуемый порядок исправлений и минимальный план стабилизации

Цель стабилизации (Stage 0 -> готовность к Stage 1) — **не строить новую архитектуру**, а довести уже написанное ядро до предсказуемого, проверяемого и чистого состояния.

### Шаг 1. Гигиена репозитория и `.gitignore`
- Добавить `*.bak` в `.gitignore`.
- По согласованию с владельцем репозитория убрать или перенести вне репозитория `core/model_router/ollama_client.py.bak` и `core/orchestrator/main.py.bak` (убедившись, что ценные отличия не потеряны: `main.py.bak` идентичен `main.py`, а `ollama_client.py.bak` — более ранняя версия).
- (Опционально) удалить лишние `.gitkeep` в уже заполненных каталогах `core/*`.

### Шаг 2. Конфигурация и зависимости
- Явно добавить `python-dotenv` в `requirements.txt` (и вынести dev-зависимости `pytest`, `pytest-asyncio`, `ruff` в `requirements-dev.txt`).
- Ввести минимальный модуль настроек (например, `core/config.py`), который загружает `.env` через `load_dotenv()` и читает `LEON_APP_NAME`, `LEON_ENV`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT` с валидацией.
- Создать локальный `.env` на основе `.env.example` (он уже в `.gitignore`).

### Шаг 3. Стабилизация ядра (`Orchestrator` + `ConversationManager` + `ModelRouter`)
- Подключить `ConversationManager` в `core/orchestrator/main.py`:
  - добавить опциональный `session_id: str | None = None` в `ChatRequest` и возвращать `session_id` в `ChatResponse`;
  - формировать историю через `ConversationManager` (чтобы `LEON_SYSTEM_PROMPT` реально отправлялся в модель);
  - сохранять реплику пользователя и ответ ассистента (только при успешном ответе модели, с проверкой на непустой `content`);
  - добавить валидацию `ChatRequest.message` (запрет пробельных строк -> HTTP 422) и определиться с поведением поля `language` (передавать как подсказку в системный/пользовательский контекст или временно убрать, чтобы не вводить API-клиентов в заблуждение).
- Улучшить обработку ошибок и логирование:
  - подключить стандартный `logging`;
  - различать `OllamaError` (502/503/504) и ошибки валидации/сессии (400/404/422), в `OllamaClient` сохранять текст ошибки из JSON-ответа Ollama;
  - учесть поведение `qwen3:8b` с `thinking` (корректная обработка пустого `content` и при необходимости явная настройка `think`).
- Перенести создание `ModelRouter`, `ConversationManager` и переиспользуемого `httpx.AsyncClient` в FastAPI `lifespan` (или аккуратную инициализацию с закрытием клиента при остановке).
- Типизировать возвращаемое значение `ModelRouter.generate()` (`dataclass` или `BaseModel`) и добавить в `/health` проверку наличия модели `OLLAMA_MODEL` (или отдельный флаг `model_available`).

### Шаг 4. Минимальные автоматические тесты
- Установить `pytest` и `pytest-asyncio` в `.venv`.
- Добавить unit-тесты в `tests/unit/`:
  - `test_conversation_manager.py` (создание/удаление сессий, лимит `max_messages`, валидация, наличие `LEON_SYSTEM_PROMPT`);
  - `test_ollama_client.py` (мок `httpx` / `MockTransport`: успешный ответ, таймаут, HTTP 404/500, битый JSON, `health()`);
  - `test_orchestrator_api.py` (`GET /`, `GET /health`, `POST /api/v1/chat` с сохранением `session_id`, пробельные сообщения, обработка `OllamaError`).
- Добавить 1 опциональный интеграционный smoke-тест в `tests/integration/` для проверки реального `Ollama + qwen3:8b`.

### Шаг 5. Базовая документация и фиксация в Git
- Добавить в `README.md` краткую секцию «Quick Start» (Python 3.13 `.venv`, `.env`, запуск `uvicorn`, запуск `pytest`).
- После прохождения всех проверок зафиксировать стабилизированное состояние отдельным коммитом (только по команде пользователя).

---

## 8. Сводка выполненных проверок (Stage 0)

| Проверка | Команда | Результат |
|---|---|---|
| Структура проекта | `find . -maxdepth 4 ...` | OK — выявлены 12 untracked-файлов, 2 `.bak`-файла, пустые `docs/architecture/*.md` |
| Git status & log | `git status -sb && git log -n 10 --stat` | OK — 1 коммит `f7050d5`, ветка `main` синхронизирована с `origin/main`, 12 untracked-файлов |
| Python и `.venv` | `python3 --version`, `.venv/bin/python --version`, `.venv/bin/pip list` | OK — системный `3.15.3`, в `.venv` — `3.13.18` |
| Компиляция Python | `.venv/bin/python -m py_compile core/...` | **PASS** (`PY_COMPILE_OK`) |
| Проверка зависимостей | `.venv/bin/pip check` | **PASS** (`No broken requirements found`); `pytest` не установлен |
| Проверка импортов и маршрутов | Импорт всех модулей `core.*`, инспекция `app.routes`, smoke `ConversationManager` | **PASS** (`IMPORTS_OK`) |
| Существующие тесты | `find tests -type f` | Тестов нет (только `.gitkeep`) |
| Сравнение `.bak` | `diff -u core/orchestrator/main.py.bak core/orchestrator/main.py` | Файлы идентичны (`MAIN_BAK_IDENTICAL`) |
| Ollama CLI и модели | `ollama --version && ollama list` | **PASS** — Ollama `0.40.26`, модель `qwen3:8b` (`5.2 GB`) установлена |
| Ollama HTTP API | `curl -fsS http://127.0.0.1:11434/api/version` и `/api/tags` | **PASS** — сервис отвечает, `qwen3:8b` (`Q4_K_M`, `thinking`) в списке |
| ASGI `/` и `/health` + `OllamaClient.health()` | `httpx.ASGITransport(app=app)` | **PASS** — `GET /` -> `200`, `OllamaClient.health()` -> `True`, `GET /health` -> `200 {"leon_core": "running", "ollama": "connected"}` |

---

## 9. Вердикт по готовности к Stage 1 (до стабилизации)

На момент первичного аудита проект **не был готов** к переходу в Stage 1 из-за отключения `ConversationManager` от оркестратора, отсутствия загрузки `.env`, логирования и тестов.

---

## 10. Итоги стабилизации Stage 0

После согласования плана выполнены следующие точечные исправления:
1. **Гигиена Git и конфигурация:**
   - В `.gitignore` добавлены правила `*.bak`, `*.orig`, `*~` (существующие `.bak`-файлы сохранены на месте без удаления).
   - В `requirements.txt` явно добавлен `python-dotenv>=1.0,<2.0`; создан `requirements-dev.txt` (`pytest`, `pytest-asyncio`) и `pytest.ini`.
   - Создан локальный `.env` (игнорируется Git) и централизованный модуль конфигурации `core/config.py` с валидацией параметров.
2. **Стабилизация ядра:**
   - `core/conversation/manager.py`: очищен `LEON_SYSTEM_PROMPT`, добавлены `max_sessions` (LRU-вытеснение), per-session `asyncio.Lock`, возврат копий сообщений, неразрушающий `build_messages()` и поддержка явного `language`.
   - `core/model_router/ollama_client.py`: переиспользуемый `httpx.AsyncClient` с `aclose()`, чтение настроек из `core/config.py`, логирование, извлечение текста ошибки Ollama при `HTTPStatusError`, проверка непустого `content` (защита от пустых ответов `qwen3:8b`) и метод `model_available()`.
   - `core/model_router/router.py`: типизированный ответ `ModelResponse`, инъекция `OllamaClient`, проброс `model_available()` и `aclose()`.
   - `core/orchestrator/main.py`: `lifespan` с закрытием клиентов, DI через `Depends`, интеграция `ConversationManager` и `LEON_SYSTEM_PROMPT` в `POST /api/v1/chat` (`session_id` в запросе и ответе, сохранение истории только после успешного ответа модели), валидация пробельных сообщений (`422`), разделённая обработка ошибок (`OllamaError -> 502`, `ValueError -> 400`, прочие `-> 500` с логированием), расширенный `GET /health` (`model`, `model_available`) и `DELETE /api/v1/sessions/{session_id}`.
3. **Тесты и документация:**
   - Добавлены unit-тесты в `tests/unit/` (16 тестов) и опциональный интеграционный тест `tests/integration/test_ollama_integration.py` (1 тест).
   - В `README.md` добавлен раздел `Quick Start`.

### Обновлённый вердикт по готовности к Stage 1

**Да — Stage 0 (Audit & Stabilization) завершён, проект готов к Stage 1.**  
Перед началом Stage 1 рекомендуется выполнить `git commit` стабилизированного состояния (не выполнялось по ограничению Stage 0).

---

## 11. Статус закрытия замечаний аудита к Release 1.0 (Stage 11)

Все проблемы, выявленные в первичном аудите Stage 0, закрыты в ходе этапов 1–10:

| Замечание Stage 0 | Статус в Release 1.0 | Где реализовано |
| :--- | :--- | :--- |
| `ConversationManager` отключён от оркестратора | **Закрыто** (Stage 1–2) | `core/orchestrator/main.py`, `core/conversation/manager.py` |
| `.env` не загружается и не валидируется | **Закрыто** (Stage 0, 10) | `core/config.py`, `.env.example` |
| Поле `language` игнорируется | **Закрыто** (Stage 4) | `core/language/` (`ru/kk/en/ko/zh` + план `uz`) |
| Нет постоянного хранилища истории и памяти | **Закрыто** (Stage 2) | `modules/memory/` (SQLite + миграции) |
| Слабая типизация и жёсткая привязка к `OllamaClient` | **Закрыто** (Stage 3) | `core/model_router/` (`AIProvider`, fallback, `ModelResponse`) |
| Отсутствие логирования и редактирования секретов | **Закрыто** (Stage 0, 10) | `core/security/logging_filter.py` |
| Пустая архитектурная документация (`docs/architecture/`) | **Закрыто** (Stage 2–11) | `SYSTEM_ARCHITECTURE.md`, `LEON_LLM.md`, `MEMORY.md`, `AGENT.md`, `VISION_AND_INTEGRATIONS.md` |
| Отсутствие тестов | **Закрыто** (Stage 0–11) | `tests/unit/`, `tests/integration/`, `tests/security/`, `tests/reliability/`, `tests/e2e/` |
| Отсутствие защиты API, лимитов, kill-switch и бэкапов | **Закрыто** (Stage 10) | `core/security/`, `core/reliability/`, `docs/SECURITY_AND_RELIABILITY_AUDIT.md` |
| Риск коммита `.bak` и локальных БД | **Закрыто** (Stage 0–10) | `.gitignore` (`*.bak`, `data/`, `*.db`, `.env`, `secrets/`) |


