import asyncio
from collections.abc import AsyncIterator
import json
import logging
from typing import Any

import httpx

from core.config import Settings, load_settings
from core.model_router.errors import (
    InvalidProviderResponseError,
    ModelNotFoundError,
    ModelRouterError,
    ProviderAPIError,
    ProviderConnectionError,
    ProviderTimeoutError,
)
from core.model_router.retry import (
    RetryPolicy,
    build_httpx_timeout,
    compute_backoff_seconds,
    execute_with_retry,
    is_retryable_error,
    parse_retry_after,
)
from core.model_router.types import RunningModelInfo


logger = logging.getLogger(__name__)


class OllamaError(ModelRouterError):
    """Base exception for Ollama communication errors."""


class OllamaClient:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        connect_timeout: float = 10.0,
        write_timeout: float = 30.0,
        pool_timeout: float = 10.0,
        max_connections: int = 10,
        max_keepalive_connections: int = 4,
        keepalive_expiry: float = 30.0,
        retry_policy: RetryPolicy | None = None,
        keep_alive: str | None = None,
        settings: Settings | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        resolved_settings = settings or load_settings()

        self.base_url = (
            base_url
            if base_url is not None
            else resolved_settings.ollama_base_url
        ).strip().rstrip("/")

        self.model = (
            model
            if model is not None
            else resolved_settings.ollama_model
        ).strip()

        self.timeout = (
            float(timeout)
            if timeout is not None
            else resolved_settings.ollama_timeout
        )
        self.connect_timeout = float(connect_timeout)
        self.write_timeout = float(write_timeout)
        self.pool_timeout = float(pool_timeout)
        self.max_connections = int(max_connections)
        self.max_keepalive_connections = int(max_keepalive_connections)
        self.keepalive_expiry = float(keepalive_expiry)
        self.retry_policy = retry_policy or RetryPolicy()
        self.keep_alive = keep_alive

        if not self.base_url:
            raise ValueError("OLLAMA_BASE_URL cannot be empty")
        if not self.model:
            raise ValueError("OLLAMA_MODEL cannot be empty")
        if self.timeout <= 0:
            raise ValueError("OLLAMA_TIMEOUT must be positive")
        if self.connect_timeout <= 0 or self.write_timeout <= 0 or self.pool_timeout <= 0:
            raise ValueError("Granular timeouts must be positive")

        self._client: httpx.AsyncClient | None = client
        self._owns_client = client is None

    def _build_timeout(self, read_timeout: float | None = None) -> httpx.Timeout:
        effective_read = float(read_timeout) if read_timeout is not None else self.timeout
        return build_httpx_timeout(
            effective_read,
            connect_timeout=self.connect_timeout,
            write_timeout=self.write_timeout,
            pool_timeout=self.pool_timeout,
        )

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            limits = httpx.Limits(
                max_connections=self.max_connections,
                max_keepalive_connections=self.max_keepalive_connections,
                keepalive_expiry=self.keepalive_expiry,
            )
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self._build_timeout(),
                limits=limits,
            )
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if (
            self._owns_client
            and self._client is not None
            and not self._client.is_closed
        ):
            await self._client.aclose()
            self._client = None

    def _extract_error_detail(
        self,
        response: httpx.Response,
    ) -> str | None:
        try:
            payload = response.json()
        except ValueError:
            return None

        if isinstance(payload, dict):
            error_text = payload.get("error")
            if isinstance(error_text, str) and error_text.strip():
                return error_text.strip()

        return None

    def _map_http_status_error(
        self,
        error: httpx.HTTPStatusError,
        *,
        target_model: str,
    ) -> ModelRouterError:
        status_code = error.response.status_code
        detail = self._extract_error_detail(error.response)
        retry_after = parse_retry_after(error.response)
        message = f"Ollama returned HTTP {status_code}"
        if detail:
            message = f"{message}: {detail}"

        logger.error("%s (model=%s)", message, target_model)

        if status_code == 404 and (
            detail is None or "not found" in detail.lower()
        ):
            return ModelNotFoundError(message)

        return ProviderAPIError(
            message,
            provider="ollama",
            status_code=status_code,
            retry_after=retry_after,
        )

    async def _post_chat_once(
        self,
        payload: dict[str, Any],
        *,
        target_model: str,
        effective_timeout: float,
    ) -> dict[str, Any]:
        client = self._get_client()
        timeout_obj = self._build_timeout(effective_timeout)

        try:
            response = await client.post(
                "/api/chat",
                json=payload,
                timeout=timeout_obj,
            )
            response.raise_for_status()

        except httpx.TimeoutException as error:
            logger.error(
                "Ollama chat request timed out after %.1fs (model=%s)",
                effective_timeout,
                target_model,
            )
            raise ProviderTimeoutError(
                "Ollama request timed out"
            ) from error

        except httpx.HTTPStatusError as error:
            raise self._map_http_status_error(
                error,
                target_model=target_model,
            ) from error

        except httpx.RequestError as error:
            logger.error(
                "Could not connect to Ollama at %s: %s",
                self.base_url,
                error,
            )
            raise ProviderConnectionError(
                "Could not connect to Ollama"
            ) from error

        try:
            data = response.json()
            if not isinstance(data, dict):
                raise TypeError("Expected JSON object")
            message = data["message"]
            content = message["content"]

        except (ValueError, KeyError, TypeError) as error:
            logger.error("Invalid JSON response received from Ollama")
            raise InvalidProviderResponseError(
                "Invalid response received from Ollama"
            ) from error

        if not isinstance(content, str):
            logger.error(
                "Ollama returned non-string content: %r",
                type(content),
            )
            raise InvalidProviderResponseError(
                "Ollama returned an invalid message"
            )

        if not content.strip():
            logger.error(
                "Ollama returned an empty response (model=%s)",
                target_model,
            )
            raise InvalidProviderResponseError(
                "Ollama returned an empty response"
            )

        return data

    async def chat_raw(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
        think: bool | None = None,
        keep_alive: str | int | None = None,
    ) -> dict[str, Any]:
        target_model = (model or self.model).strip()
        if not target_model:
            raise ValueError("Model name cannot be empty")

        effective_timeout = float(timeout) if timeout is not None else self.timeout
        if effective_timeout <= 0:
            raise ValueError("Timeout must be positive")

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
        }
        if think is not None:
            payload["think"] = think

        effective_keep_alive = (
            keep_alive if keep_alive is not None else self.keep_alive
        )
        if effective_keep_alive is not None:
            payload["keep_alive"] = effective_keep_alive

        return await execute_with_retry(
            lambda: self._post_chat_once(
                payload,
                target_model=target_model,
                effective_timeout=effective_timeout,
            ),
            policy=self.retry_policy,
            label=f"ollama/chat({target_model})",
        )

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
        think: bool | None = None,
        keep_alive: str | int | None = None,
    ) -> str:
        try:
            data = await self.chat_raw(
                messages,
                model=model,
                timeout=timeout,
                think=think,
                keep_alive=keep_alive,
            )
        except OllamaError:
            raise
        except ModelRouterError as error:
            raise OllamaError(str(error)) from error

        return str(data["message"]["content"])

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
        think: bool | None = None,
        keep_alive: str | int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        target_model = (model or self.model).strip()
        if not target_model:
            raise ValueError("Model name cannot be empty")

        effective_timeout = float(timeout) if timeout is not None else self.timeout
        if effective_timeout <= 0:
            raise ValueError("Timeout must be positive")

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": True,
        }
        if think is not None:
            payload["think"] = think

        effective_keep_alive = (
            keep_alive if keep_alive is not None else self.keep_alive
        )
        if effective_keep_alive is not None:
            payload["keep_alive"] = effective_keep_alive

        timeout_obj = self._build_timeout(effective_timeout)
        attempt = 0

        while True:
            yielded_any = False
            client = self._get_client()
            try:
                async with client.stream(
                    "POST",
                    "/api/chat",
                    json=payload,
                    timeout=timeout_obj,
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        response.raise_for_status()

                    async for line in response.aiter_lines():
                        stripped = line.strip()
                        if not stripped:
                            continue
                        try:
                            chunk = json.loads(stripped)
                        except ValueError as error:
                            raise InvalidProviderResponseError(
                                "Invalid stream chunk received from Ollama"
                            ) from error

                        if not isinstance(chunk, dict):
                            raise InvalidProviderResponseError(
                                "Invalid stream chunk received from Ollama"
                            )
                        yielded_any = True
                        yield chunk
                return

            except httpx.TimeoutException as error:
                mapped: ModelRouterError = ProviderTimeoutError(
                    "Ollama request timed out"
                )
                mapped.__cause__ = error
            except httpx.HTTPStatusError as error:
                mapped = self._map_http_status_error(
                    error,
                    target_model=target_model,
                )
                mapped.__cause__ = error
            except httpx.RequestError as error:
                mapped = ProviderConnectionError("Could not connect to Ollama")
                mapped.__cause__ = error

            if (
                yielded_any
                or attempt >= self.retry_policy.max_retries
                or not is_retryable_error(mapped, self.retry_policy)
            ):
                raise mapped

            retry_after = (
                mapped.retry_after
                if isinstance(mapped, ProviderAPIError)
                else None
            )
            delay = compute_backoff_seconds(
                attempt,
                self.retry_policy,
                retry_after=retry_after,
            )
            attempt += 1
            logger.warning(
                "Transient failure in ollama/stream(%s) before first chunk "
                "(attempt %d/%d): %s; retrying in %.2fs",
                target_model,
                attempt,
                self.retry_policy.max_retries,
                mapped,
                delay,
            )
            if delay > 0:
                await asyncio.sleep(delay)

    async def health(self) -> bool:
        client = self._get_client()
        try:
            response = await client.get(
                "/api/version",
                timeout=self._build_timeout(5.0),
            )
            return response.status_code == 200

        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[str]:
        client = self._get_client()
        try:
            response = await client.get(
                "/api/tags",
                timeout=self._build_timeout(5.0),
            )
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError):
            return []

        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            return []

        names: list[str] = []
        for item in models:
            if not isinstance(item, dict):
                continue
            model_name = item.get("name") or item.get("model")
            if isinstance(model_name, str) and model_name.strip():
                names.append(model_name.strip())

        return names

    async def list_running_models(self) -> list[RunningModelInfo]:
        """Inspect models currently loaded in Ollama memory/VRAM via GET /api/ps."""
        client = self._get_client()
        try:
            response = await client.get(
                "/api/ps",
                timeout=self._build_timeout(5.0),
            )
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError):
            return []

        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            return []

        running: list[RunningModelInfo] = []
        for item in models:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("model")
            if not isinstance(name, str) or not name.strip():
                continue
            size_val = item.get("size")
            vram_val = item.get("size_vram")
            digest = item.get("digest")
            expires_at = item.get("expires_at")
            running.append(
                RunningModelInfo(
                    name=name.strip(),
                    size_bytes=int(size_val) if isinstance(size_val, int) else None,
                    size_vram_bytes=(
                        int(vram_val) if isinstance(vram_val, int) else None
                    ),
                    digest=str(digest) if isinstance(digest, str) else None,
                    expires_at=(
                        str(expires_at) if isinstance(expires_at, str) else None
                    ),
                )
            )
        return running

    async def unload_model(self, model: str | None = None) -> bool:
        """Request immediate VRAM release (`keep_alive: 0`) for a loaded Ollama model.

        Best-effort: returns True on HTTP 200, False cleanly on unsupported or
        offline endpoints without crashing active callers.
        """
        target = (model or self.model).strip()
        if not target:
            return False

        client = self._get_client()
        try:
            response = await client.post(
                "/api/generate",
                json={"model": target, "keep_alive": 0},
                timeout=self._build_timeout(min(10.0, self.timeout)),
            )
            if response.status_code == 200:
                logger.info("Unloaded Ollama model '%s' from VRAM (keep_alive=0)", target)
                return True
            logger.debug(
                "Ollama unload_model('%s') returned HTTP %d",
                target,
                response.status_code,
            )
            return False
        except httpx.HTTPError as error:
            logger.debug("Ollama unload_model('%s') skipped: %s", target, error)
            return False

    async def model_available(self, model: str | None = None) -> bool:
        target = (model or self.model).strip()
        if not target:
            return False

        installed = set(await self.list_models())
        if target in installed:
            return True
        if ":" not in target and f"{target}:latest" in installed:
            return True

        return False
