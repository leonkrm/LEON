import json

import httpx
import pytest

from core.model_router.ollama_client import OllamaClient, OllamaError


@pytest.mark.asyncio
async def test_chat_success() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "Hello from LEON"}},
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
            client=http_client,
        )
        reply = await client.chat([{"role": "user", "content": "Hi"}])

    assert reply == "Hello from LEON"
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["body"]["model"] == "qwen3:8b"
    assert captured["body"]["stream"] is False


@pytest.mark.asyncio
async def test_chat_raises_on_http_error_with_detail() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": "model 'missing:latest' not found"},
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=transport,
    ) as http_client:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434",
            model="missing:latest",
            timeout=30,
            client=http_client,
        )
        with pytest.raises(OllamaError, match="HTTP 404: model 'missing:latest' not found"):
            await client.chat([{"role": "user", "content": "Hi"}])


@pytest.mark.asyncio
async def test_chat_raises_on_empty_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "   "}},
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
            client=http_client,
        )
        with pytest.raises(OllamaError, match="empty response"):
            await client.chat([{"role": "user", "content": "Hi"}])


@pytest.mark.asyncio
async def test_chat_raises_on_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=transport,
    ) as http_client:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434",
            model="qwen3:8b",
            timeout=10,
            client=http_client,
        )
        with pytest.raises(OllamaError, match="timed out"):
            await client.chat([{"role": "user", "content": "Hi"}])


@pytest.mark.asyncio
async def test_health_and_model_available() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.26"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen3:8b", "model": "qwen3:8b"}]},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=transport,
    ) as http_client:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434",
            model="qwen3:8b",
            timeout=10,
            client=http_client,
        )
        assert await client.health() is True
        assert await client.model_available() is True

        other = OllamaClient(
            base_url="http://127.0.0.1:11434",
            model="other:7b",
            timeout=10,
            client=http_client,
        )
        assert await other.model_available() is False
