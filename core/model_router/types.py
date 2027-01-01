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
class RunningModelInfo:
    """Represents a local model currently resident in runtime memory / GPU VRAM."""

    name: str
    size_bytes: int | None = None
    size_vram_bytes: int | None = None
    digest: str | None = None
    expires_at: str | None = None

    @property
    def size_vram_mb(self) -> int | None:
        if self.size_vram_bytes is None:
            return None
        return self.size_vram_bytes // (1024 * 1024)


@dataclass(frozen=True)
class ModelResourceProfile:
    """Declarative resource footprint metadata for resource-aware routing."""

    model: str
    estimated_vram_mb: int | None = None
    estimated_ram_mb: int | None = None
    quantization: str | None = None
    context_length: int | None = None
    tier: str = "standard"


@dataclass(frozen=True)
class ResourceAssessment:
    """Evaluation result of whether a candidate route fits live RAM/VRAM budgets."""

    fits_budget: bool
    route: RouteTarget
    available_ram_mb: int | None
    free_vram_mb: int | None
    required_ram_mb: int | None
    required_vram_mb: int | None
    reason: str
    downgraded_from: RouteTarget | None = None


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
