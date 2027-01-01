from abc import ABC, abstractmethod
import asyncio
from collections.abc import AsyncIterator
import json
import logging
import time
from typing import Any

import httpx

from core.model_router.config import ProviderConfig, resolve_api_key
from core.model_router.errors import (
    InvalidProviderResponseError,
    ModelNotFoundError,
    ModelRouterError,
    ProviderAPIError,
    ProviderConnectionError,
    ProviderDisabledError,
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
from core.model_router.types import (
    ModelResponse,
    ModelStreamChunk,
    ModelUsage,
)


logger = logging.getLogger(__name__)


class CloudProviderBase(ABC):
    """Base architecture for remote cloud AI providers.

    Secrets are resolved exclusively from environment variables declared in
    ProviderConfig.api_key_env and are never persisted in source code or logs.
    """

    def __init__(
        self,
        config: ProviderConfig,
        *,
        client: httpx.AsyncClient | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._owns_client = client is None
        self._retry_policy = retry_policy or config.build_retry_policy()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, "
            f"enabled={self._config.enabled}, default_model={self.default_model!r})"
        )

    @property
    def name(self) -> str:
        return self._config.name

    @property
    def default_model(self) -> str:
        return self._config.default_model

    @property
    def is_local(self) -> bool:
        return False

    @property
    def supports_streaming(self) -> bool:
        return True

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def _require_ready(self) -> str:
        if not self._config.enabled:
            raise ProviderDisabledError(
                f"Cloud provider '{self.name}' is disabled in configuration"
            )

        api_key = resolve_api_key(self._config.api_key_env)
        if not api_key:
            env_hint = self._config.api_key_env or "API_KEY"
            raise ProviderDisabledError(
                f"Cloud provider '{self.name}' is missing credentials in "
                f"environment variable '{env_hint}'"
            )

        return api_key

    def _build_timeout(self, read_timeout: float | None = None) -> httpx.Timeout:
        effective = (
            float(read_timeout)
            if read_timeout is not None
            else self._config.timeout
        )
        return build_httpx_timeout(
            effective,
            connect_timeout=self._config.connect_timeout,
            write_timeout=self._config.write_timeout,
            pool_timeout=self._config.pool_timeout,
        )

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            limits = httpx.Limits(
                max_connections=self._config.max_connections,
                max_keepalive_connections=self._config.max_keepalive_connections,
                keepalive_expiry=self._config.keepalive_expiry,
            )
            self._client = httpx.AsyncClient(
                base_url=self._config.base_url,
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

    async def health(self) -> bool:
        if not self._config.enabled:
            return False
        return resolve_api_key(self._config.api_key_env) is not None

    async def list_models(self) -> list[str]:
        return list(self._config.models)

    async def model_available(self, model: str | None = None) -> bool:
        if not await self.health():
            return False
        target = (model or self.default_model).strip()
        if not target:
            return False
        return not self._config.models or target in self._config.models

    @abstractmethod
    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> ModelResponse: ...

    @abstractmethod
    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[ModelStreamChunk]: ...


class OpenAICompatibleProvider(CloudProviderBase):
    """Adapter for OpenAI-compatible chat completion APIs.

    Disabled by default in configs/models.yaml so LEON never performs paid
    network requests unless explicitly configured and enabled by the user.
    """

    def _extract_error_detail(self, response: httpx.Response) -> str | None:
        try:
            payload = response.json()
        except ValueError:
            return None

        if isinstance(payload, dict):
            error_obj = payload.get("error")
            if isinstance(error_obj, dict):
                message = error_obj.get("message")
                if isinstance(message, str) and message.strip():
                    return message.strip()
            elif isinstance(error_obj, str) and error_obj.strip():
                return error_obj.strip()

        return None

    def _map_http_error(
        self,
        error: httpx.HTTPStatusError,
        *,
        target_model: str,
    ) -> ModelNotFoundError | ProviderAPIError:
        status_code = error.response.status_code
        detail = self._extract_error_detail(error.response)
        retry_after = parse_retry_after(error.response)
        message = f"Provider '{self.name}' returned HTTP {status_code}"
        if detail:
            message = f"{message}: {detail}"

        logger.error("%s (model=%s)", message, target_model)

        if status_code == 404 and (
            detail is None
            or "model" in detail.lower()
            or "not found" in detail.lower()
        ):
            return ModelNotFoundError(message)

        return ProviderAPIError(
            message,
            provider=self.name,
            status_code=status_code,
            retry_after=retry_after,
        )

    async def _post_generate_once(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
        *,
        target_model: str,
        effective_timeout: float,
    ) -> ModelResponse:
        client = self._get_client()
        started = time.perf_counter()

        try:
            response = await client.post(
                "/chat/completions",
                json=payload,
                headers=headers,
                timeout=self._build_timeout(effective_timeout),
            )
            response.raise_for_status()
        except httpx.TimeoutException as error:
            raise ProviderTimeoutError(
                f"Provider '{self.name}' request timed out"
            ) from error
        except httpx.HTTPStatusError as error:
            raise self._map_http_error(error, target_model=target_model) from error
        except httpx.RequestError as error:
            raise ProviderConnectionError(
                f"Could not connect to provider '{self.name}'"
            ) from error

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        try:
            data = response.json()
            choices = data["choices"]
            if not isinstance(choices, list) or not choices:
                raise KeyError("choices")
            first = choices[0]
            content = first["message"]["content"]
        except (ValueError, KeyError, TypeError, IndexError) as error:
            raise InvalidProviderResponseError(
                f"Invalid response received from provider '{self.name}'"
            ) from error

        if not isinstance(content, str) or not content.strip():
            raise InvalidProviderResponseError(
                f"Provider '{self.name}' returned an empty or invalid response"
            )

        usage_raw = data.get("usage")
        usage: ModelUsage | None = None
        if isinstance(usage_raw, dict):
            usage = ModelUsage(
                prompt_tokens=usage_raw.get("prompt_tokens"),
                completion_tokens=usage_raw.get("completion_tokens"),
                total_tokens=usage_raw.get("total_tokens"),
            )

        finish_reason = first.get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            finish_reason = str(finish_reason)

        return ModelResponse(
            model=str(data.get("model") or target_model),
            provider=self.name,
            content=content,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
        )

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> ModelResponse:
        api_key = self._require_ready()
        target_model = (model or self.default_model).strip()
        effective_timeout = (
            float(timeout) if timeout is not None else self._config.timeout
        )
        if effective_timeout <= 0:
            raise ValueError("Timeout must be positive")

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        return await execute_with_retry(
            lambda: self._post_generate_once(
                payload,
                headers,
                target_model=target_model,
                effective_timeout=effective_timeout,
            ),
            policy=self._retry_policy,
            label=f"{self.name}/generate({target_model})",
        )

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[ModelStreamChunk]:
        api_key = self._require_ready()
        target_model = (model or self.default_model).strip()
        effective_timeout = (
            float(timeout) if timeout is not None else self._config.timeout
        )
        if effective_timeout <= 0:
            raise ValueError("Timeout must be positive")

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": True,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        timeout_obj = self._build_timeout(effective_timeout)
        attempt = 0

        while True:
            received_text = False
            yielded_any = False
            client = self._get_client()

            try:
                async with client.stream(
                    "POST",
                    "/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=timeout_obj,
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        response.raise_for_status()

                    async for line in response.aiter_lines():
                        stripped = line.strip()
                        if not stripped or not stripped.startswith("data:"):
                            continue
                        raw_data = stripped[len("data:") :].strip()
                        if raw_data == "[DONE]":
                            yielded_any = True
                            yield ModelStreamChunk(
                                model=target_model,
                                provider=self.name,
                                delta="",
                                done=True,
                            )
                            break

                        try:
                            chunk = json.loads(raw_data)
                            choices = chunk.get("choices") or []
                            first = choices[0] if choices else {}
                            delta_obj = first.get("delta") or {}
                            delta = delta_obj.get("content", "")
                        except (ValueError, TypeError, AttributeError) as error:
                            raise InvalidProviderResponseError(
                                f"Invalid stream chunk from provider '{self.name}'"
                            ) from error

                        if not isinstance(delta, str):
                            raise InvalidProviderResponseError(
                                f"Invalid stream content from provider '{self.name}'"
                            )
                        if delta:
                            received_text = True
                            yielded_any = True
                            yield ModelStreamChunk(
                                model=str(chunk.get("model") or target_model),
                                provider=self.name,
                                delta=delta,
                                done=False,
                                finish_reason=first.get("finish_reason"),
                            )
                if not received_text:
                    raise InvalidProviderResponseError(
                        f"Provider '{self.name}' stream returned an empty response"
                    )
                return

            except httpx.TimeoutException as error:
                mapped: ModelRouterError = ProviderTimeoutError(
                    f"Provider '{self.name}' stream timed out"
                )
                mapped.__cause__ = error
            except httpx.HTTPStatusError as error:
                mapped = self._map_http_error(error, target_model=target_model)
                mapped.__cause__ = error
            except httpx.RequestError as error:
                mapped = ProviderConnectionError(
                    f"Could not connect to provider '{self.name}'"
                )
                mapped.__cause__ = error

            if (
                yielded_any
                or attempt >= self._retry_policy.max_retries
                or not is_retryable_error(mapped, self._retry_policy)
            ):
                raise mapped

            retry_after = (
                mapped.retry_after
                if isinstance(mapped, ProviderAPIError)
                else None
            )
            delay = compute_backoff_seconds(
                attempt,
                self._retry_policy,
                retry_after=retry_after,
            )
            attempt += 1
            logger.warning(
                "Transient failure in %s/stream(%s) before first chunk "
                "(attempt %d/%d): %s; retrying in %.2fs",
                self.name,
                target_model,
                attempt,
                self._retry_policy.max_retries,
                mapped,
                delay,
            )
            if delay > 0:
                await asyncio.sleep(delay)
