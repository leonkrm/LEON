import asyncio
from collections.abc import AsyncIterator
import time

from core.model_router.config import ProviderConfig
from core.model_router.errors import InvalidProviderResponseError
from core.model_router.ollama_client import OllamaClient
from core.model_router.types import (
    ModelResponse,
    ModelStreamChunk,
    ModelUsage,
)


class OllamaProvider:
    """Local Ollama provider implementing the unified AIProvider contract.

    Respects 6 GB VRAM hardware constraints by serializing concurrent local
    GPU requests via a semaphore (default max_concurrent_requests=1).
    """

    def __init__(
        self,
        *,
        client: OllamaClient | None = None,
        config: ProviderConfig | None = None,
        name: str = "ollama",
        max_concurrent_requests: int | None = None,
    ) -> None:
        self._name = config.name if config is not None else name
        self._config = config
        self._client = client or OllamaClient(
            base_url=config.base_url if config is not None else None,
            model=config.default_model if config is not None else None,
            timeout=config.timeout if config is not None else None,
            keep_alive=config.keep_alive if config is not None else None,
        )
        concurrency = (
            max_concurrent_requests
            if max_concurrent_requests is not None
            else (config.max_concurrent_requests if config is not None else 1)
        )
        if concurrency < 1:
            raise ValueError("max_concurrent_requests must be at least 1")

        self._gpu_semaphore = asyncio.Semaphore(concurrency)
        self._active_loaded_model: str | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def default_model(self) -> str:
        return self._client.model

    @property
    def is_local(self) -> bool:
        return True

    @property
    def supports_streaming(self) -> bool:
        return True

    @property
    def active_loaded_model(self) -> str | None:
        return self._active_loaded_model

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> ModelResponse:
        target_model = (model or self.default_model).strip()
        started = time.perf_counter()

        async with self._gpu_semaphore:
            data = await self._client.chat_raw(
                messages,
                model=target_model,
                timeout=timeout,
            )
            self._active_loaded_model = target_model

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        content = str(data["message"]["content"])
        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")
        usage: ModelUsage | None = None
        if isinstance(prompt_tokens, int) or isinstance(completion_tokens, int):
            total = (
                (prompt_tokens or 0) + (completion_tokens or 0)
                if (
                    isinstance(prompt_tokens, int)
                    and isinstance(completion_tokens, int)
                )
                else None
            )
            usage = ModelUsage(
                prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
                completion_tokens=(
                    completion_tokens if isinstance(completion_tokens, int) else None
                ),
                total_tokens=total,
            )

        finish_reason = data.get("done_reason")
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

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[ModelStreamChunk]:
        target_model = (model or self.default_model).strip()
        received_text = False

        async with self._gpu_semaphore:
            async for chunk in self._client.chat_stream(
                messages,
                model=target_model,
                timeout=timeout,
            ):
                message_obj = chunk.get("message") or {}
                if not isinstance(message_obj, dict):
                    raise InvalidProviderResponseError(
                        "Ollama stream returned an invalid message object"
                    )
                delta = message_obj.get("content", "")
                if not isinstance(delta, str):
                    raise InvalidProviderResponseError(
                        "Ollama stream returned non-string content"
                    )
                if delta:
                    received_text = True

                done = bool(chunk.get("done", False))
                finish_reason = chunk.get("done_reason")
                if finish_reason is not None and not isinstance(finish_reason, str):
                    finish_reason = str(finish_reason)

                if delta or done:
                    yield ModelStreamChunk(
                        model=str(chunk.get("model") or target_model),
                        provider=self.name,
                        delta=delta,
                        done=done,
                        finish_reason=finish_reason,
                    )

            self._active_loaded_model = target_model

        if not received_text:
            raise InvalidProviderResponseError(
                "Ollama stream returned an empty response"
            )

    async def health(self) -> bool:
        return await self._client.health()

    async def model_available(self, model: str | None = None) -> bool:
        return await self._client.model_available(model)

    async def list_models(self) -> list[str]:
        return await self._client.list_models()

    async def aclose(self) -> None:
        await self._client.aclose()
