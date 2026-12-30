from collections import Counter
import hashlib
import math
import re
from typing import Any

import httpx

from modules.knowledge.exceptions import EmbeddingError, InsufficientMemoryError
from modules.knowledge.hardware import HardwareMemoryGuard


_TOKEN_PATTERN = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)


def _is_cjk_or_hangul(char: str) -> bool:
    code = ord(char)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xAC00 <= code <= 0xD7A3
        or 0x3040 <= code <= 0x30FF
    )


def extract_multilingual_features(text: str) -> Counter[str]:
    """Extract multilingual word, morphological stem, and character n-gram features."""
    counts: Counter[str] = Counter()
    lowered = text.casefold()

    for token in _TOKEN_PATTERN.findall(lowered):
        has_cjk = any(_is_cjk_or_hangul(ch) for ch in token)
        if has_cjk:
            # CJK / Hangul unigrams and bigrams handle unspaced East Asian text.
            for ch in token:
                if _is_cjk_or_hangul(ch):
                    counts[f"c1:{ch}"] += 1
            for i in range(len(token) - 1):
                counts[f"c2:{token[i : i + 2]}"] += 2
            if len(token) >= 2:
                counts[f"w:{token}"] += 2
            continue

        if len(token) >= 2:
            counts[f"w:{token}"] += 2
        if len(token) >= 5:
            counts[f"p4:{token[:4]}"] += 1
            counts[f"p5:{token[:5]}"] += 1
        elif len(token) == 4:
            counts[f"p4:{token}"] += 1

        if len(token) >= 3:
            padded = f"^{token}$"
            for i in range(len(padded) - 2):
                counts[f"g3:{padded[i : i + 3]}"] += 1
        if len(token) >= 5:
            for i in range(len(token) - 3):
                counts[f"g4:{token[i : i + 4]}"] += 1

    return counts


class LocalMultilingualEmbeddingProvider:
    """CPU-only, zero-VRAM multilingual dense embedding provider.

    Uses signed feature hashing (Johnson-Lindenstrauss projection) over
    multilingual words, morphological prefixes, and character n-grams across
    Russian, Kazakh, English, Korean, and Chinese.
    """

    def __init__(self, *, dimension: int = 384) -> None:
        if dimension < 64:
            raise ValueError("dimension must be at least 64")
        self._dimension = dimension

    @property
    def provider_name(self) -> str:
        return "local_cpu"

    @property
    def model_name(self) -> str:
        return f"leon-multilingual-hash-{self._dimension}"

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def device(self) -> str:
        return "cpu"

    def _embed_one(self, text: str) -> list[float]:
        features = extract_multilingual_features(text)
        vector = [0.0] * self._dimension
        if not features:
            return vector

        dim = self._dimension
        for feature, raw_count in features.items():
            digest = hashlib.blake2b(
                feature.encode("utf-8"),
                digest_size=8,
            ).digest()
            hashed = int.from_bytes(digest, "little")
            bucket = hashed % dim
            sign = 1.0 if ((hashed >> 63) & 1) == 0 else -1.0
            weight = 1.0 + math.log(raw_count)
            vector[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0.0:
            inv = 1.0 / norm
            vector = [v * inv for v in vector]

        return vector

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


class OllamaEmbeddingProvider:
    """Optional Ollama /api/embed provider with VRAM safety checks.

    Never loads large embedding models onto a 6 GB GPU without checking
    available VRAM via HardwareMemoryGuard; falls back to CPU (num_gpu=0)
    or raises InsufficientMemoryError if GPU was strictly required.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "nomic-embed-text",
        dimension: int = 768,
        timeout: float = 60.0,
        required_vram_mb: int = 1024,
        prefer_gpu: bool = False,
        require_gpu: bool = False,
        memory_guard: HardwareMemoryGuard | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self._model = model.strip()
        self._dimension = dimension
        self.timeout = timeout
        self.required_vram_mb = required_vram_mb
        self.prefer_gpu = prefer_gpu
        self.require_gpu = require_gpu
        self.memory_guard = memory_guard or HardwareMemoryGuard()
        self._client = client
        self._owns_client = client is None
        self._resolved_device = "cpu"

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def device(self) -> str:
        return self._resolved_device

    def _select_num_gpu(self) -> int:
        if not self.prefer_gpu and not self.require_gpu:
            self._resolved_device = "cpu"
            return 0

        if self.memory_guard.can_use_gpu(self.required_vram_mb):
            self._resolved_device = "gpu"
            return -1

        if self.require_gpu:
            raise InsufficientMemoryError(
                f"Insufficient free GPU VRAM to load embedding model '{self._model}' "
                f"(requires >= {self.required_vram_mb} MB + headroom)"
            )

        self._resolved_device = "cpu"
        return 0

    def _get_client(self) -> httpx.Client:
        if self._client is None or self._client.is_closed:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
            )
            self._owns_client = True
        return self._client

    def close(self) -> None:
        if (
            self._owns_client
            and self._client is not None
            and not self._client.is_closed
        ):
            self._client.close()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        num_gpu = self._select_num_gpu()
        payload: dict[str, Any] = {
            "model": self._model,
            "input": texts,
            "options": {"num_gpu": num_gpu},
        }
        client = self._get_client()

        try:
            response = client.post("/api/embed", json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as error:
            raise EmbeddingError(
                f"Ollama embedding request failed: {error}"
            ) from error
        except ValueError as error:
            raise EmbeddingError("Ollama returned invalid JSON for embeddings") from error

        embeddings = data.get("embeddings") if isinstance(data, dict) else None
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise EmbeddingError("Ollama returned malformed embeddings payload")

        normalized: list[list[float]] = []
        for vec in embeddings:
            if not isinstance(vec, list) or not vec:
                raise EmbeddingError("Empty embedding vector returned by Ollama")
            floats = [float(v) for v in vec]
            norm = math.sqrt(sum(v * v for v in floats))
            if norm > 0.0:
                floats = [v / norm for v in floats]
            normalized.append(floats)

        self._dimension = len(normalized[0])
        return normalized

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]
