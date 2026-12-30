from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from core.model_router.types import ModelResponse, ModelStreamChunk


@runtime_checkable
class AIProvider(Protocol):
    """Unified contract implemented by every local and cloud AI provider."""

    @property
    def name(self) -> str: ...

    @property
    def default_model(self) -> str: ...

    @property
    def is_local(self) -> bool: ...

    @property
    def supports_streaming(self) -> bool: ...

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> ModelResponse: ...

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[ModelStreamChunk]: ...

    async def health(self) -> bool: ...

    async def model_available(self, model: str | None = None) -> bool: ...

    async def list_models(self) -> list[str]: ...

    async def aclose(self) -> None: ...
