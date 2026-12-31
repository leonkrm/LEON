import os
from typing import Any

import httpx


class LeonAPIError(RuntimeError):
    """Raised when LEON Core returns an HTTP error or invalid payload."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code


class LeonConnectionError(LeonAPIError):
    """Raised when LEON Core API cannot be reached."""


class LeonRequestCancelledError(LeonAPIError):
    """Raised when an in-flight Desktop API request is cancelled by the user."""


class LeonAPIClient:
    """Thin HTTP client connecting LEON Desktop to LEON Core API.

    Contains zero AI, memory, knowledge, agent, or speech business logic.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        timeout: float = 180.0,
        api_token: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.timeout = timeout
        if api_token is not None:
            self._api_token: str | None = api_token.strip() or None
        else:
            env_token = os.getenv("LEON_API_TOKEN", "").strip()
            self._api_token = env_token or None
        self._client = client
        self._owns_client = client is None

    @property
    def has_api_token(self) -> bool:
        return bool(self._api_token)

    def set_api_token(self, api_token: str | None) -> None:
        self._api_token = api_token.strip() if api_token and api_token.strip() else None

    def _scrub_secret(self, text: str) -> str:
        if self._api_token and self._api_token in text:
            return text.replace(self._api_token, "[REDACTED_TOKEN]")
        return text

    def __repr__(self) -> str:
        return (
            f"LeonAPIClient(base_url={self.base_url!r}, "
            f"auth_configured={self.has_api_token})"
        )

    def _get_client(self) -> httpx.Client:
        if self._client is None or self._client.is_closed:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
            )
            self._owns_client = True
        return self._client

    def set_base_url(self, base_url: str) -> None:
        cleaned = base_url.strip().rstrip("/")
        if not cleaned:
            raise ValueError("API base URL cannot be empty")
        if cleaned != self.base_url:
            self.close()
            self.base_url = cleaned

    def close(self) -> None:
        if (
            self._owns_client
            and self._client is not None
            and not self._client.is_closed
        ):
            self._client.close()
            self._client = None

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            raise LeonRequestCancelledError("Request cancelled")

        ephemeral_client: httpx.Client | None = None
        if self._owns_client and cancel_token is not None:
            # Isolated per-request client so cancelling aborts only this socket safely.
            ephemeral_client = httpx.Client(
                base_url=self.base_url,
                timeout=timeout if timeout is not None else self.timeout,
            )
            cancel_token.register_abort(ephemeral_client.close)
            client = ephemeral_client
        else:
            client = self._get_client()

        try:
            kwargs: dict[str, Any] = {}
            if json is not None:
                kwargs["json"] = json
            if params is not None:
                kwargs["params"] = params
            if self._api_token:
                kwargs["headers"] = {"Authorization": f"Bearer {self._api_token}"}
            if timeout is not None and self._owns_client and ephemeral_client is None:
                kwargs["timeout"] = timeout
            response = client.request(method, path, **kwargs)
        except httpx.TimeoutException as error:
            if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                raise LeonRequestCancelledError("Request cancelled") from error
            raise LeonConnectionError(
                f"LEON Core request timed out ({method} {path})"
            ) from error
        except (httpx.HTTPError, RuntimeError, OSError) as error:
            if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                raise LeonRequestCancelledError("Request cancelled") from error
            raise LeonConnectionError(
                self._scrub_secret(
                    f"Could not connect to LEON Core at {self.base_url}: {error}"
                )
            ) from error
        finally:
            if ephemeral_client is not None:
                try:
                    if not ephemeral_client.is_closed:
                        ephemeral_client.close()
                except Exception:
                    pass

        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            raise LeonRequestCancelledError("Request cancelled")

        if response.status_code >= 400:
            detail = f"HTTP {response.status_code}"
            try:
                body = response.json()
                if isinstance(body, dict) and body.get("detail"):
                    detail = str(body["detail"])
            except ValueError:
                pass
            raise LeonAPIError(
                self._scrub_secret(detail),
                status_code=response.status_code,
            )

        try:
            data = response.json()
        except ValueError as error:
            raise LeonAPIError("Invalid JSON received from LEON Core") from error

        if not isinstance(data, dict):
            raise LeonAPIError("Unexpected response format from LEON Core")
        return data

    # --- Core & Health ---
    def get_root(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request("GET", "/", timeout=5.0, cancel_token=cancel_token)

    def get_health(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=5.0, cancel_token=cancel_token)

    def get_models(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request("GET", "/api/v1/models", timeout=10.0, cancel_token=cancel_token)

    def set_active_model(
        self,
        model: str,
        *,
        provider: str | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": model}
        if provider:
            payload["provider"] = provider
        return self._request(
            "PUT",
            "/api/v1/models/active",
            json=payload,
            cancel_token=cancel_token,
        )

    # --- Sessions & Chat ---
    def list_sessions(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request("GET", "/api/v1/sessions", cancel_token=cancel_token)

    def create_session(
        self,
        *,
        language: str = "auto",
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/sessions",
            json={"language": language},
            cancel_token=cancel_token,
        )

    def get_session_messages(
        self,
        session_id: str,
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/v1/sessions/{session_id}/messages",
            cancel_token=cancel_token,
        )

    def delete_session(
        self,
        session_id: str,
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "DELETE",
            f"/api/v1/sessions/{session_id}",
            cancel_token=cancel_token,
        )

    def chat(
        self,
        message: str,
        *,
        session_id: str | None = None,
        language: str = "auto",
        model: str | None = None,
        provider: str | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"message": message, "language": language}
        if session_id:
            payload["session_id"] = session_id
        if model:
            payload["model"] = model
        if provider:
            payload["provider"] = provider
        return self._request(
            "POST",
            "/api/v1/chat",
            json=payload,
            cancel_token=cancel_token,
        )

    # --- Language ---
    def get_languages(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request("GET", "/api/v1/languages", cancel_token=cancel_token)

    def get_user_language(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/preferences/language",
            cancel_token=cancel_token,
        )

    def set_user_language(
        self,
        language: str,
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "PUT",
            "/api/v1/preferences/language",
            json={"language": language},
            cancel_token=cancel_token,
        )

    def get_session_language(
        self,
        session_id: str,
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/v1/sessions/{session_id}/language",
            cancel_token=cancel_token,
        )

    def set_session_language(
        self,
        session_id: str,
        language: str,
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "PUT",
            f"/api/v1/sessions/{session_id}/language",
            json={"language": language},
            cancel_token=cancel_token,
        )

    # --- Memory ---
    def get_memory_stats(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request("GET", "/api/v1/memory/stats", cancel_token=cancel_token)

    def get_memory_consent(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request("GET", "/api/v1/memory/consent", cancel_token=cancel_token)

    def update_memory_consent(
        self,
        *,
        allow_long_term_memory: bool | None = None,
        allow_auto_extraction: bool | None = None,
        require_explicit_confirmation: bool | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if allow_long_term_memory is not None:
            payload["allow_long_term_memory"] = allow_long_term_memory
        if allow_auto_extraction is not None:
            payload["allow_auto_extraction"] = allow_auto_extraction
        if require_explicit_confirmation is not None:
            payload["require_explicit_confirmation"] = require_explicit_confirmation
        return self._request(
            "PUT",
            "/api/v1/memory/consent",
            json=payload,
            cancel_token=cancel_token,
        )

    def list_memories(
        self,
        *,
        query: str | None = None,
        category: str | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if query:
            params["q"] = query
        if category and category != "all":
            params["category"] = category
        return self._request(
            "GET",
            "/api/v1/memory/entries",
            params=params,
            cancel_token=cancel_token,
        )

    def create_memory(
        self,
        content: str,
        *,
        category: str = "note",
        importance: int = 3,
        tags: list[str] | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/memory/entries",
            json={
                "content": content,
                "category": category,
                "importance": importance,
                "tags": tags or [],
            },
            cancel_token=cancel_token,
        )

    def delete_memory(
        self,
        memory_id: str,
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "DELETE",
            f"/api/v1/memory/entries/{memory_id}",
            cancel_token=cancel_token,
        )

    # --- Knowledge & RAG ---
    def list_documents(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/knowledge/documents",
            cancel_token=cancel_token,
        )

    def ingest_document(
        self,
        file_path: str,
        *,
        reindex: bool = False,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/knowledge/documents",
            json={"file_path": file_path, "reindex": reindex},
            cancel_token=cancel_token,
        )

    def delete_document(
        self,
        doc_id: str,
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "DELETE",
            f"/api/v1/knowledge/documents/{doc_id}",
            cancel_token=cancel_token,
        )

    def reindex_document(
        self,
        doc_id: str,
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/knowledge/documents/{doc_id}/reindex",
            cancel_token=cancel_token,
        )

    def search_knowledge(
        self,
        query: str,
        *,
        top_k: int = 5,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/knowledge/search",
            json={"query": query, "top_k": top_k},
            cancel_token=cancel_token,
        )

    def ask_knowledge(
        self,
        query: str,
        *,
        top_k: int = 5,
        language: str = "auto",
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/knowledge/ask",
            json={"query": query, "top_k": top_k, "language": language},
            cancel_token=cancel_token,
        )

    # --- Agents & Approvals ---
    def list_agents(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request("GET", "/api/v1/agents", cancel_token=cancel_token)

    def list_tasks(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request("GET", "/api/v1/agents/tasks", cancel_token=cancel_token)

    def run_agent_task(
        self,
        goal: str,
        *,
        agent_name: str | None = None,
        steps: list[dict[str, Any]] | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"goal": goal}
        if agent_name:
            payload["agent_name"] = agent_name
        if steps is not None:
            payload["steps"] = steps
        return self._request(
            "POST",
            "/api/v1/agents/tasks",
            json=payload,
            cancel_token=cancel_token,
        )

    def get_task(
        self,
        task_id: str,
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/v1/agents/tasks/{task_id}",
            cancel_token=cancel_token,
        )

    def cancel_task(
        self,
        task_id: str,
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/agents/tasks/{task_id}/cancel",
            cancel_token=cancel_token,
        )

    def list_approvals(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/agents/approvals",
            cancel_token=cancel_token,
        )

    def approve_action(
        self,
        approval_id: str,
        *,
        note: str | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/agents/approvals/{approval_id}/approve",
            json={"note": note},
            cancel_token=cancel_token,
        )

    def deny_action(
        self,
        approval_id: str,
        *,
        note: str | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/agents/approvals/{approval_id}/deny",
            json={"note": note},
            cancel_token=cancel_token,
        )

    # --- Speech & Voice ---
    def get_speech_status(self, *, cancel_token: Any | None = None) -> dict[str, Any]:
        return self._request("GET", "/api/v1/speech/status", cancel_token=cancel_token)

    def create_voice_session(
        self,
        *,
        language: str = "auto",
        require_wake_word: bool = False,
        chat_session_id: str | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "language": language,
            "require_wake_word": require_wake_word,
        }
        if chat_session_id:
            payload["chat_session_id"] = chat_session_id
        return self._request(
            "POST",
            "/api/v1/speech/sessions",
            json=payload,
            cancel_token=cancel_token,
        )

    def send_voice_audio(
        self,
        voice_session_id: str,
        audio_base64: str,
        *,
        play_audio: bool = False,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/speech/sessions/{voice_session_id}/turn",
            json={"audio_base64": audio_base64, "play_audio": play_audio},
            cancel_token=cancel_token,
        )

    def listen_voice_turn(
        self,
        voice_session_id: str,
        *,
        duration_seconds: float = 4.0,
        play_audio: bool = True,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/speech/sessions/{voice_session_id}/listen",
            json={
                "duration_seconds": duration_seconds,
                "play_audio": play_audio,
            },
            cancel_token=cancel_token,
        )

    def stop_voice_playback(
        self,
        voice_session_id: str,
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/speech/sessions/{voice_session_id}/stop",
            cancel_token=cancel_token,
        )

    def restart_voice_session(
        self,
        voice_session_id: str,
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/speech/sessions/{voice_session_id}/restart",
            cancel_token=cancel_token,
        )

    def synthesize_speech(
        self,
        text: str,
        *,
        language: str = "auto",
        speed: float = 1.0,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/speech/synthesize",
            json={"text": text, "language": language, "speed": speed},
            cancel_token=cancel_token,
        )
