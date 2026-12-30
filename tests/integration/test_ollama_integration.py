import os

import pytest

from core.model_router.ollama_client import OllamaClient


pytestmark = pytest.mark.skipif(
    os.getenv("LEON_RUN_INTEGRATION") != "1",
    reason="Set LEON_RUN_INTEGRATION=1 to run live Ollama integration tests",
)


@pytest.mark.asyncio
async def test_live_ollama_health_and_model_available() -> None:
    client = OllamaClient()
    try:
        assert await client.health() is True
        assert await client.model_available() is True
    finally:
        await client.aclose()
