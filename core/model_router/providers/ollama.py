import asyncio
from collections.abc import AsyncIterator
import logging
import time

from core.model_router.config import ProviderConfig
from core.model_router.errors import InvalidProviderResponseError
from core.model_router.ollama_client import OllamaClient
from core.model_router.types import (
    ModelResponse,
    ModelStreamChunk,
    ModelUsage,
    RunningModelInfo,
)


logger = logging.getLogger(__name__)


class OllamaProvider:
    """Local Ollama provider implementing the unified AIProvider contract.

    Respects 6 GB VRAM hardware constraints by serializing concurrent local
    GPU requests via a semaphore (default max_concurrent_requests=1) and
    optionally unloading previously loaded models (`keep_alive: 0`) on switch.
    """

    def __init__(
        self,
        *,
        client: OllamaClient | None = None,
        config: ProviderConfig | None = None,
        name: str = "ollama",
        max_concurrent_requests: int | None = None,
        auto_unload_on_switch: bool = True,
    ) -> None:
        self._name = config.name if config is not None else name
        self._config = config
        if client is not None:
            self._client = client
        elif config is not None:
            self._client = OllamaClient(
                base_url=config.base_url,
                model=config.default_model,
                timeout=config.timeout,
                connect_timeout=config.connect_timeout,
                write_timeout=config.write_timeout,
                pool_timeout=config.pool_timeout,
                max_connections=config.max_connections,
                max_keepalive_connections=config.max_keepalive_connections,
                keepalive_expiry=config.keepalive_expiry,
                retry_policy=config.build_retry_policy(),
                keep_alive=config.keep_alive,
            )
        else:
            self._client = OllamaClient()

        concurrency = (
            max_concurrent_requests
            if max_concurrent_requests is not None
            else (config.max_concurrent_requests if config is not None else 1)
        )
        if concurrency < 1:
            raise ValueError("max_concurrent_requests must be at least 1")

        self._gpu_semaphore = asyncio.Semaphore(concurrency)
        self._active_loaded_model: str | None = None
        self._auto_unload_on_switch = bool(auto_unload_on_switch)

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

    async def _maybe_unload_before_switch(self, target_model: str) -> None:
        """Unload previous GPU-resident model before loading a different local model."""
        if (
            self._auto_unload_on_switch
            and self._active_loaded_model is not None
            and self._active_loaded_model != target_model
            and hasattr(self._client, "unload_model")
        ):
            previous = self._active_loaded_model
            logger.info(
                "Switching local model %s -> %s; releasing previous VRAM first",
                previous,
                target_model,
            )
            await self._client.unload_model(previous)
            self._active_loaded_model = None

    async def unload_model(self, model: str | None = None) -> bool:
        """Explicitly unload a local model from Ollama GPU VRAM (`keep_alive: 0`)."""
        target = (model or self._active_loaded_model or self.default_model).strip()
        if not target or not hasattr(self._client, "unload_model"):
            return False

        async with self._gpu_semaphore:
            unloaded = await self._client.unload_model(target)
            if self._active_loaded_model == target:
                self._active_loaded_model = None
            return unloaded

    async def list_running_models(self) -> list[RunningModelInfo]:
        if not hasattr(self._client, "list_running_models"):
            return []
        return await self._client.list_running_models()

    async def unload_all_models(self) -> list[str]:
        """Unload tracked and `/api/ps`-reported local models to free GPU VRAM."""
        if not hasattr(self._client, "unload_model"):
            return []

        unloaded: list[str] = []
        async with self._gpu_semaphore:
            candidates: list[str] = []
            if hasattr(self._client, "list_running_models"):
                for running in await self._client.list_running_models():
                    if running.name not in candidates:
                        candidates.append(running.name)
            if (
                self._active_loaded_model is not None
                and self._active_loaded_model not in candidates
            ):
                candidates.append(self._active_loaded_model)

            for model_name in candidates:
                if await self._client.unload_model(model_name):
                    unloaded.append(model_name)

            self._active_loaded_model = None
        return unloaded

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
            await self._maybe_unload_before_switch(target_model)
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
            await self._maybe_unload_before_switch(target_model)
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
