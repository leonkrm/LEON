from abc import ABC, abstractmethod
import base64
import json
import re
from typing import Any

import httpx

from modules.vision.exceptions import (
    VisionModelError,
    VisionModelUnavailableError,
    VisionTimeoutError,
)
from modules.vision.types import ImageDescription, LoadedImage


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class VisionModelProvider(ABC):
    """Unified provider contract for multimodal vision-language models."""

    name: str
    default_model: str
    is_local: bool
    estimated_ram_mb: int = 512
    estimated_vram_mb: int = 0
    require_gpu: bool = False

    @abstractmethod
    async def describe_image(
        self,
        image: LoadedImage,
        *,
        prompt: str | None = None,
        language: str = "auto",
        model: str | None = None,
    ) -> ImageDescription:
        """Generate a structured description of the image."""

    @abstractmethod
    async def health(self) -> bool:
        """Check whether the vision backend is reachable."""

    @abstractmethod
    async def model_available(self, model: str | None = None) -> bool:
        """Check whether the target vision model is available."""

    async def aclose(self) -> None:
        return None


def _parse_structured_description(
    raw_content: str,
    *,
    model: str,
    provider: str,
    language: str,
) -> tuple[ImageDescription, dict[str, Any]]:
    text = raw_content.strip()
    if not text:
        raise VisionModelError("Vision model returned an empty description")

    parsed: dict[str, Any] | None = None
    fence_match = _JSON_FENCE_RE.search(text)
    candidate = fence_match.group(1) if fence_match else text
    if candidate.startswith("{") and candidate.endswith("}"):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                parsed = obj
        except ValueError:
            parsed = None

    if parsed is not None:
        summary = str(parsed.get("summary") or "").strip()
        if not summary:
            raise VisionModelError(
                "Vision model JSON response is missing a non-empty 'summary'"
            )
        details = tuple(
            str(item).strip()
            for item in (parsed.get("details") or [])
            if str(item).strip()
        )
        objects = tuple(
            str(item).strip()
            for item in (parsed.get("objects") or [])
            if str(item).strip()
        )
        ocr_text = parsed.get("text_in_image")
        text_in_image = str(ocr_text).strip() if ocr_text else None
        extra_features = {
            k: v
            for k, v in parsed.items()
            if k not in {"summary", "details", "objects", "text_in_image"}
        }
        return (
            ImageDescription(
                summary=summary,
                details=details,
                objects_mentioned=objects,
                text_in_image=text_in_image,
                model=model,
                provider=provider,
                language=language,
            ),
            extra_features,
        )

    return (
        ImageDescription(
            summary=text,
            model=model,
            provider=provider,
            language=language,
        ),
        {},
    )


class OllamaVisionProvider(VisionModelProvider):
    """Local multimodal vision provider using Ollama /api/chat `images` API."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        default_model: str = "qwen2.5vl:7b",
        timeout: float = 90.0,
        estimated_ram_mb: int = 1024,
        estimated_vram_mb: int = 4500,
        require_gpu: bool = False,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = "ollama-vision"
        self.base_url = base_url.strip().rstrip("/")
        self.default_model = default_model.strip()
        self.timeout = timeout
        self.is_local = True
        self.estimated_ram_mb = estimated_ram_mb
        self.estimated_vram_mb = estimated_vram_mb
        self.require_gpu = require_gpu
        self._client = client
        self._owns_client = client is None
        self.last_semantic_features: dict[str, Any] = {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout,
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
        try:
            resp = await self._get_client().get("/api/version", timeout=5.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def model_available(self, model: str | None = None) -> bool:
        target = (model or self.default_model).strip()
        try:
            resp = await self._get_client().get("/api/tags", timeout=5.0)
            if resp.status_code != 200:
                return False
            data = resp.json()
        except (httpx.HTTPError, ValueError):
            return False

        if not isinstance(data, dict):
            return False
        models = data.get("models")
        if not isinstance(models, list):
            return False
        names = {
            str(item.get("name") or item.get("model") or "")
            for item in models
            if isinstance(item, dict)
        }
        return target in names

    async def describe_image(
        self,
        image: LoadedImage,
        *,
        prompt: str | None = None,
        language: str = "auto",
        model: str | None = None,
    ) -> ImageDescription:
        target_model = (model or self.default_model).strip()
        if not target_model:
            raise VisionModelError("Vision model name cannot be empty")

        user_prompt = (
            prompt.strip()
            if prompt and prompt.strip()
            else (
                "Describe this image accurately and concisely. "
                "Return JSON with keys: summary, details (list), objects (list), "
                "text_in_image (string or null)."
            )
        )
        if language and language != "auto":
            user_prompt += f" Respond in language '{language}'."

        b64_image = base64.b64encode(image.raw_bytes).decode("ascii")
        payload = {
            "model": target_model,
            "messages": [
                {
                    "role": "user",
                    "content": user_prompt,
                    "images": [b64_image],
                }
            ],
            "stream": False,
        }

        try:
            response = await self._get_client().post(
                "/api/chat",
                json=payload,
                timeout=self.timeout,
            )
        except httpx.TimeoutException as error:
            raise VisionTimeoutError(
                f"Vision model '{target_model}' timed out after {self.timeout}s"
            ) from error
        except httpx.ConnectError as error:
            raise VisionModelUnavailableError(
                f"Could not connect to Ollama vision server at {self.base_url}"
            ) from error
        except httpx.HTTPError as error:
            raise VisionModelError(
                f"Vision model HTTP request failed: {error}"
            ) from error

        if response.status_code == 404:
            raise VisionModelUnavailableError(
                f"Vision model '{target_model}' is not available on Ollama"
            )
        if response.status_code >= 500:
            raise VisionModelUnavailableError(
                f"Vision backend returned HTTP {response.status_code}"
            )
        if response.status_code >= 400:
            raise VisionModelError(
                f"Vision model request rejected with HTTP {response.status_code}"
            )

        try:
            body = response.json()
        except ValueError as error:
            raise VisionModelError(
                "Vision model returned malformed JSON payload"
            ) from error

        if not isinstance(body, dict):
            raise VisionModelError("Vision model response must be a JSON object")

        message = body.get("message")
        if not isinstance(message, dict) or not isinstance(
            message.get("content"), str
        ):
            raise VisionModelError(
                "Vision model response missing valid 'message.content' field"
            )

        description, semantic_features = _parse_structured_description(
            message["content"],
            model=str(body.get("model") or target_model),
            provider=self.name,
            language=language,
        )
        self.last_semantic_features = semantic_features
        return description
