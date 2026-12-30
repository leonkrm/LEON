import asyncio
import json

import httpx
import pytest

from core.model_router.config import ProviderConfig
from core.model_router.errors import (
    InvalidProviderResponseError,
    ModelNotFoundError,
    ProviderAPIError,
    ProviderConnectionError,
    ProviderDisabledError,
    ProviderTimeoutError,
)
from core.model_router.ollama_client import OllamaClient
from core.model_router.provider import AIProvider
from core.model_router.providers import OllamaProvider, OpenAICompatibleProvider


@pytest.mark.asyncio
async def test_ollama_provider_generate_usage_and_protocol() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "model": "qwen3:8b",
                "message": {"role": "assistant", "content": "Привет от LEON"},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 12,
                "eval_count": 8,
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=transport,
    ) as http_client:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434",
            model="qwen3:8b",
            timeout=30,
            keep_alive="5m",
            client=http_client,
        )
        provider = OllamaProvider(client=client)
        assert isinstance(provider, AIProvider)
        assert provider.is_local is True
        assert provider.supports_streaming is True

        response = await provider.generate([{"role": "user", "content": "Привет"}])

    assert response.provider == "ollama"
    assert response.model == "qwen3:8b"
    assert response.content == "Привет от LEON"
    assert response.finish_reason == "stop"
    assert response.usage is not None
    assert response.usage.prompt_tokens == 12
    assert response.usage.completion_tokens == 8
    assert response.usage.total_tokens == 20
    assert response.latency_ms is not None and response.latency_ms >= 0
    assert captured["body"]["keep_alive"] == "5m"
    assert provider.active_loaded_model == "qwen3:8b"


@pytest.mark.asyncio
async def test_ollama_provider_stream_and_error_normalization() -> None:
    ndjson = "\n".join(
        [
            json.dumps({"model": "qwen3:8b", "message": {"content": "Hello "}, "done": False}),
            json.dumps({"model": "qwen3:8b", "message": {"content": "LEON"}, "done": False}),
            json.dumps({"model": "qwen3:8b", "message": {"content": ""}, "done": True, "done_reason": "stop"}),
        ]
    )

    def stream_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=ndjson)

    transport = httpx.MockTransport(stream_handler)
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=transport,
    ) as http_client:
        provider = OllamaProvider(
            client=OllamaClient(
                base_url="http://127.0.0.1:11434",
                model="qwen3:8b",
                timeout=30,
                client=http_client,
            )
        )
        chunks = [
            chunk
            async for chunk in provider.stream([{"role": "user", "content": "Hi"}])
        ]

    assert "".join(c.delta for c in chunks) == "Hello LEON"
    assert chunks[-1].done is True
    assert chunks[-1].finish_reason == "stop"

    # Error normalization cases
    async def run_with_handler(fn) -> None:
        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:11434",
            transport=httpx.MockTransport(fn),
        ) as hc:
            prov = OllamaProvider(
                client=OllamaClient(
                    base_url="http://127.0.0.1:11434",
                    model="missing:7b",
                    timeout=10,
                    client=hc,
                )
            )
            await prov.generate([{"role": "user", "content": "Hi"}])

    with pytest.raises(ModelNotFoundError):
        await run_with_handler(
            lambda _: httpx.Response(404, json={"error": "model 'missing:7b' not found"})
        )

    with pytest.raises(ProviderAPIError) as api_exc:
        await run_with_handler(
            lambda _: httpx.Response(500, json={"error": "internal failure"})
        )
    assert api_exc.value.status_code == 500

    with pytest.raises(ProviderTimeoutError):
        await run_with_handler(lambda _: (_ for _ in ()).throw(httpx.ReadTimeout("timeout")))

    with pytest.raises(ProviderConnectionError):
        await run_with_handler(
            lambda _: (_ for _ in ()).throw(httpx.ConnectError("connection refused"))
        )

    with pytest.raises(InvalidProviderResponseError):
        await run_with_handler(lambda _: httpx.Response(200, json={"unexpected": True}))


@pytest.mark.asyncio
async def test_ollama_provider_serializes_local_gpu_requests() -> None:
    """Verify max_concurrent_requests=1 protects 6 GB VRAM against concurrent GPU overload."""
    in_flight = 0
    max_observed = 0

    class SlowOllamaClient:
        model = "qwen3:8b"
        base_url = "http://127.0.0.1:11434"
        timeout = 30.0

        async def chat_raw(self, messages, *, model=None, timeout=None):
            nonlocal in_flight, max_observed
            in_flight += 1
            max_observed = max(max_observed, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1
            return {
                "model": model or self.model,
                "message": {"content": "ok"},
                "done": True,
            }

        async def aclose(self) -> None:
            return None

    provider = OllamaProvider(
        client=SlowOllamaClient(),  # type: ignore[arg-type]
        max_concurrent_requests=1,
    )
    results = await asyncio.gather(
        provider.generate([{"role": "user", "content": "one"}]),
        provider.generate([{"role": "user", "content": "two"}]),
    )
    assert len(results) == 2
    assert max_observed == 1


@pytest.mark.asyncio
async def test_cloud_provider_disabled_and_missing_secret_never_calls_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200)

    async with httpx.AsyncClient(
        base_url="https://api.example.invalid/v1",
        transport=httpx.MockTransport(fail_if_called),
    ) as http_client:
        disabled_cfg = ProviderConfig(
            name="openai",
            kind="openai_compatible",
            enabled=False,
            is_local=False,
            base_url="https://api.example.invalid/v1",
            default_model="gpt-4o-mini",
            api_key_env="TEST_CLOUD_API_KEY",
        )
        disabled_provider = OpenAICompatibleProvider(disabled_cfg, client=http_client)
        assert isinstance(disabled_provider, AIProvider)
        assert await disabled_provider.health() is False
        with pytest.raises(ProviderDisabledError, match="disabled"):
            await disabled_provider.generate([{"role": "user", "content": "hi"}])

        monkeypatch.delenv("TEST_CLOUD_API_KEY", raising=False)
        enabled_no_key_cfg = ProviderConfig(
            name="openai",
            kind="openai_compatible",
            enabled=True,
            is_local=False,
            base_url="https://api.example.invalid/v1",
            default_model="gpt-4o-mini",
            api_key_env="TEST_CLOUD_API_KEY",
        )
        no_key_provider = OpenAICompatibleProvider(enabled_no_key_cfg, client=http_client)
        assert await no_key_provider.health() is False
        with pytest.raises(ProviderDisabledError, match="TEST_CLOUD_API_KEY"):
            await no_key_provider.generate([{"role": "user", "content": "hi"}])

    assert called is False


@pytest.mark.asyncio
async def test_cloud_provider_mocked_generate_stream_and_secret_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_value = "test-mock-secret-do-not-leak-98765"
    monkeypatch.setenv("TEST_CLOUD_API_KEY", secret_value)

    seen_auth_header: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth_header.append(request.headers.get("Authorization", ""))
        body = json.loads(request.content.decode())
        if body.get("stream"):
            sse = (
                'data: {"model":"gpt-4o-mini","choices":[{"delta":{"content":"Hi "}}]}\n\n'
                'data: {"model":"gpt-4o-mini","choices":[{"delta":{"content":"cloud"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse)

        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Cloud reply"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8,
                },
            },
        )

    cfg = ProviderConfig(
        name="openai",
        kind="openai_compatible",
        enabled=True,
        is_local=False,
        base_url="https://api.example.invalid/v1",
        default_model="gpt-4o-mini",
        models=("gpt-4o-mini",),
        api_key_env="TEST_CLOUD_API_KEY",
    )

    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(handler),
    ) as http_client:
        provider = OpenAICompatibleProvider(cfg, client=http_client)
        assert secret_value not in repr(provider)
        assert await provider.health() is True
        assert await provider.model_available("gpt-4o-mini") is True

        resp = await provider.generate([{"role": "user", "content": "hello"}])
        assert resp.provider == "openai"
        assert resp.model == "gpt-4o-mini"
        assert resp.content == "Cloud reply"
        assert resp.usage is not None and resp.usage.total_tokens == 8

        chunks = [
            chunk
            async for chunk in provider.stream([{"role": "user", "content": "hello"}])
        ]
        assert "".join(c.delta for c in chunks) == "Hi cloud"
        assert chunks[-1].done is True

    assert seen_auth_header == [f"Bearer {secret_value}", f"Bearer {secret_value}"]
