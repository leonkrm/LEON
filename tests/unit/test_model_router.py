from collections.abc import AsyncIterator

import pytest

from core.model_router.config import (
    HardwareLimitsConfig,
    ModelRouterConfig,
    ProviderConfig,
    load_router_config,
)
from core.model_router.errors import (
    FallbackExhaustedError,
    InvalidProviderResponseError,
    ModelNotFoundError,
    ProviderAPIError,
    ProviderDisabledError,
    ProviderNotFoundError,
    ProviderTimeoutError,
)
from core.model_router.router import ModelRouter
from core.model_router.types import ModelResponse, ModelStreamChunk, RouteTarget


class MockAIProvider:
    def __init__(
        self,
        name: str,
        default_model: str,
        *,
        is_local: bool = True,
        healthy: bool = True,
        available_models: set[str] | None = None,
        fail_with: Exception | None = None,
        fail_stream_after_first: Exception | None = None,
    ) -> None:
        self._name = name
        self._default_model = default_model
        self._is_local = is_local
        self.healthy = healthy
        self.available_models = (
            available_models if available_models is not None else {default_model}
        )
        self.fail_with = fail_with
        self.fail_stream_after_first = fail_stream_after_first
        self.calls: list[tuple[str, list[dict[str, str]]]] = []
        self.closed = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def default_model(self) -> str:
        return self._default_model

    @property
    def is_local(self) -> bool:
        return self._is_local

    @property
    def supports_streaming(self) -> bool:
        return True

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> ModelResponse:
        target_model = model or self._default_model
        self.calls.append((target_model, list(messages)))
        if self.fail_with is not None:
            raise self.fail_with
        return ModelResponse(
            model=target_model,
            provider=self._name,
            content=f"[{self._name}/{target_model}] {messages[-1]['content']}",
            finish_reason="stop",
        )

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[ModelStreamChunk]:
        target_model = model or self._default_model
        self.calls.append((target_model, list(messages)))
        if self.fail_with is not None:
            raise self.fail_with

        yield ModelStreamChunk(
            model=target_model,
            provider=self._name,
            delta="part1-",
            done=False,
        )
        if self.fail_stream_after_first is not None:
            raise self.fail_stream_after_first
        yield ModelStreamChunk(
            model=target_model,
            provider=self._name,
            delta="part2",
            done=True,
            finish_reason="stop",
        )

    async def health(self) -> bool:
        return self.healthy

    async def model_available(self, model: str | None = None) -> bool:
        target = model or self._default_model
        return self.healthy and target in self.available_models

    async def list_models(self) -> list[str]:
        return sorted(self.available_models)

    async def aclose(self) -> None:
        self.closed = True


def test_load_default_models_yaml_respects_hardware_and_safety() -> None:
    cfg = load_router_config()

    assert cfg.default_provider == "ollama"
    assert cfg.default_model == "qwen3:8b"
    assert cfg.hardware.gpu_vram_gb == 6.0
    assert cfg.hardware.system_ram_gb == 16.0
    assert cfg.hardware.max_concurrent_local_models == 1
    assert cfg.hardware.max_concurrent_local_requests == 1
    assert cfg.fallback_chain == ()

    assert cfg.providers["ollama"].enabled is True
    assert cfg.providers["ollama"].is_local is True
    assert cfg.providers["openai"].enabled is False
    assert cfg.providers["openai"].api_key_env == "OPENAI_API_KEY"
    assert cfg.providers["openrouter"].enabled is False


@pytest.mark.asyncio
async def test_unknown_provider_and_disabled_provider_errors() -> None:
    primary = MockAIProvider("ollama", "qwen3:8b")
    disabled_cloud = MockAIProvider("openai", "gpt-4o-mini", is_local=False)
    config = ModelRouterConfig(
        default_provider="ollama",
        default_model="qwen3:8b",
        providers={
            "ollama": ProviderConfig(
                name="ollama",
                kind="ollama",
                enabled=True,
                is_local=True,
                base_url="http://127.0.0.1:11434",
                default_model="qwen3:8b",
            ),
            "openai": ProviderConfig(
                name="openai",
                kind="openai_compatible",
                enabled=False,
                is_local=False,
                base_url="https://api.openai.com/v1",
                default_model="gpt-4o-mini",
                api_key_env="OPENAI_API_KEY",
            ),
        },
        hardware=HardwareLimitsConfig(),
    )
    router = ModelRouter(
        config=config,
        providers={"ollama": primary, "openai": disabled_cloud},
    )

    with pytest.raises(ProviderNotFoundError):
        await router.generate([{"role": "user", "content": "hi"}], provider="unknown")

    with pytest.raises(ProviderDisabledError):
        await router.generate([{"role": "user", "content": "hi"}], provider="openai")

    health = await router.check_health()
    assert health.available is True
    assert health.providers["ollama"].available is True
    assert health.providers["openai"].enabled is False
    assert health.providers["openai"].available is False


@pytest.mark.asyncio
async def test_model_switching_and_provider_slash_model_syntax() -> None:
    ollama = MockAIProvider(
        "ollama",
        "qwen3:8b",
        available_models={"qwen3:8b", "qwen3:4b"},
    )
    backup = MockAIProvider("cloud_mock", "fast-model", is_local=False)
    router = ModelRouter(providers={"ollama": ollama, "cloud_mock": backup})

    # Per-request override via explicit model
    r1 = await router.generate([{"role": "user", "content": "a"}], model="qwen3:4b")
    assert r1.provider == "ollama"
    assert r1.model == "qwen3:4b"

    # Per-request override via "provider/model" syntax
    r2 = await router.generate(
        [{"role": "user", "content": "b"}],
        model="cloud_mock/fast-model",
    )
    assert r2.provider == "cloud_mock"
    assert r2.model == "fast-model"

    # Persistent active route switch
    new_route = router.set_active_model("qwen3:4b", provider="ollama")
    assert new_route == RouteTarget(provider="ollama", model="qwen3:4b")
    assert router.get_active_route() == new_route

    r3 = await router.generate([{"role": "user", "content": "c"}])
    assert r3.provider == "ollama"
    assert r3.model == "qwen3:4b"

    with pytest.raises(ProviderNotFoundError):
        router.set_active_model("some-model", provider="missing")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "primary_error",
    [
        ProviderTimeoutError("timed out"),
        ModelNotFoundError("model not found"),
        ProviderAPIError("HTTP 503", provider="ollama", status_code=503),
        InvalidProviderResponseError("malformed json"),
    ],
)
async def test_fallback_succeeds_across_error_types(
    primary_error: Exception,
) -> None:
    primary = MockAIProvider("ollama", "qwen3:8b", fail_with=primary_error)
    secondary = MockAIProvider("backup", "fallback-model", is_local=False)
    config = ModelRouterConfig(
        default_provider="ollama",
        default_model="qwen3:8b",
        providers={
            "ollama": ProviderConfig(
                name="ollama",
                kind="ollama",
                enabled=True,
                is_local=True,
                base_url="http://127.0.0.1:11434",
                default_model="qwen3:8b",
            ),
            "backup": ProviderConfig(
                name="backup",
                kind="openai_compatible",
                enabled=True,
                is_local=False,
                base_url="https://backup.invalid/v1",
                default_model="fallback-model",
            ),
        },
        fallback_chain=(RouteTarget(provider="backup", model="fallback-model"),),
    )
    router = ModelRouter(
        config=config,
        providers={"ollama": primary, "backup": secondary},
    )

    resp = await router.generate([{"role": "user", "content": "help"}])
    assert resp.provider == "backup"
    assert resp.model == "fallback-model"
    assert resp.fallback_used is True
    assert resp.requested_model == "qwen3:8b"

    # Disabling fallback propagates the primary error directly.
    with pytest.raises(type(primary_error)):
        await router.generate(
            [{"role": "user", "content": "help"}],
            allow_fallback=False,
        )


@pytest.mark.asyncio
async def test_fallback_exhausted_and_streaming_fallback() -> None:
    primary = MockAIProvider(
        "ollama",
        "qwen3:8b",
        fail_with=ProviderTimeoutError("primary timeout"),
    )
    secondary = MockAIProvider(
        "backup",
        "fallback-model",
        is_local=False,
        fail_with=ProviderAPIError("HTTP 500", provider="backup", status_code=500),
    )
    config = ModelRouterConfig(
        default_provider="ollama",
        default_model="qwen3:8b",
        providers={
            "ollama": ProviderConfig(
                name="ollama",
                kind="ollama",
                enabled=True,
                is_local=True,
                base_url="http://127.0.0.1:11434",
                default_model="qwen3:8b",
            ),
            "backup": ProviderConfig(
                name="backup",
                kind="openai_compatible",
                enabled=True,
                is_local=False,
                base_url="https://backup.invalid/v1",
                default_model="fallback-model",
            ),
        },
        fallback_chain=(RouteTarget(provider="backup", model="fallback-model"),),
    )
    router = ModelRouter(
        config=config,
        providers={"ollama": primary, "backup": secondary},
    )

    with pytest.raises(FallbackExhaustedError) as exc_info:
        await router.generate([{"role": "user", "content": "hi"}])
    assert len(exc_info.value.attempts) == 2

    # When backup recovers, streaming falls back cleanly before first chunk.
    secondary.fail_with = None
    chunks = [
        chunk async for chunk in router.stream([{"role": "user", "content": "hi"}])
    ]
    assert "".join(c.delta for c in chunks) == "part1-part2"
    assert all(c.fallback_used for c in chunks)
    assert chunks[0].provider == "backup"

    # Mid-stream failure must NOT splice chunks from fallback.
    primary.fail_with = None
    primary.fail_stream_after_first = ProviderTimeoutError("mid-stream timeout")
    received: list[str] = []
    with pytest.raises(ProviderTimeoutError, match="mid-stream"):
        async for chunk in router.stream([{"role": "user", "content": "hi"}]):
            received.append(chunk.delta)
    assert received == ["part1-"]

    await router.aclose()
    assert primary.closed is True
    assert secondary.closed is True
