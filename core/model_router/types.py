from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class ModelRequest:
    messages: list[dict[str, str]]
    model: str | None = None
    provider: str | None = None
    timeout: float | None = None
    stream: bool = False
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelResponse:
    model: str
    provider: str
    content: str
    finish_reason: str | None = None
    usage: ModelUsage | None = None
    latency_ms: float | None = None
    fallback_used: bool = False
    requested_model: str | None = None


@dataclass(frozen=True)
class ModelStreamChunk:
    model: str
    provider: str
    delta: str
    done: bool = False
    finish_reason: str | None = None
    fallback_used: bool = False


@dataclass(frozen=True)
class RouteTarget:
    provider: str
    model: str


@dataclass(frozen=True)
class ProviderHealth:
    provider: str
    available: bool
    default_model: str | None
    model_available: bool
    is_local: bool
    enabled: bool = True
    detail: str | None = None


@dataclass(frozen=True)
class RouterHealth:
    default_provider: str
    default_model: str
    available: bool
    model_available: bool
    providers: dict[str, ProviderHealth]
