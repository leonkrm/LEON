from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import yaml

from core.config import PROJECT_ROOT, Settings, load_settings
from core.model_router.retry import RetryPolicy
from core.model_router.types import ModelResourceProfile, RouteTarget


DEFAULT_MODELS_CONFIG_PATH = PROJECT_ROOT / "configs" / "models.yaml"


@dataclass(frozen=True)
class HardwareLimitsConfig:
    """Hardware awareness metadata (baseline: RTX 4050 6 GB VRAM, 16 GB RAM)."""

    gpu_vram_gb: float = 6.0
    system_ram_gb: float = 16.0
    max_concurrent_local_models: int = 1
    max_concurrent_local_requests: int = 1
    vram_headroom_mb: int = 256
    ram_headroom_mb: int = 1024
    auto_unload_on_switch: bool = True
    enforce_resource_limits: bool = False

    def __post_init__(self) -> None:
        if self.gpu_vram_gb <= 0:
            raise ValueError("gpu_vram_gb must be positive")
        if self.system_ram_gb <= 0:
            raise ValueError("system_ram_gb must be positive")
        if self.max_concurrent_local_models < 1:
            raise ValueError("max_concurrent_local_models must be at least 1")
        if self.max_concurrent_local_requests < 1:
            raise ValueError("max_concurrent_local_requests must be at least 1")
        if self.vram_headroom_mb < 0:
            raise ValueError("vram_headroom_mb must be non-negative")
        if self.ram_headroom_mb < 0:
            raise ValueError("ram_headroom_mb must be non-negative")


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    kind: str
    enabled: bool
    is_local: bool
    base_url: str
    default_model: str
    models: tuple[str, ...] = ()
    timeout: float = 180.0
    connect_timeout: float = 10.0
    write_timeout: float = 30.0
    pool_timeout: float = 10.0
    max_connections: int = 10
    max_keepalive_connections: int = 5
    keepalive_expiry: float = 30.0
    max_retries: int = 2
    retry_backoff_seconds: float = 0.1
    retry_max_backoff_seconds: float = 4.0
    retry_on_timeout: bool = False
    api_key_env: str | None = None
    max_concurrent_requests: int = 1
    keep_alive: str | None = None
    model_profiles: dict[str, ModelResourceProfile] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Provider name cannot be empty")
        if not self.kind.strip():
            raise ValueError("Provider kind cannot be empty")
        if not self.base_url.strip():
            raise ValueError(f"Provider '{self.name}' base_url cannot be empty")
        if not self.default_model.strip():
            raise ValueError(
                f"Provider '{self.name}' default_model cannot be empty"
            )
        if self.timeout <= 0:
            raise ValueError(f"Provider '{self.name}' timeout must be positive")
        if self.connect_timeout <= 0:
            raise ValueError(
                f"Provider '{self.name}' connect_timeout must be positive"
            )
        if self.write_timeout <= 0:
            raise ValueError(
                f"Provider '{self.name}' write_timeout must be positive"
            )
        if self.pool_timeout <= 0:
            raise ValueError(
                f"Provider '{self.name}' pool_timeout must be positive"
            )
        if self.max_connections < 1:
            raise ValueError(
                f"Provider '{self.name}' max_connections must be at least 1"
            )
        if self.max_keepalive_connections < 0:
            raise ValueError(
                f"Provider '{self.name}' max_keepalive_connections must be >= 0"
            )
        if self.max_retries < 0:
            raise ValueError(
                f"Provider '{self.name}' max_retries must be non-negative"
            )
        if self.max_concurrent_requests < 1:
            raise ValueError(
                f"Provider '{self.name}' max_concurrent_requests must be at least 1"
            )

    def build_retry_policy(self) -> RetryPolicy:
        return RetryPolicy(
            max_retries=self.max_retries,
            initial_backoff_seconds=self.retry_backoff_seconds,
            max_backoff_seconds=self.retry_max_backoff_seconds,
            retry_on_timeout=self.retry_on_timeout,
        )


@dataclass(frozen=True)
class ModelRouterConfig:
    default_provider: str
    default_model: str
    providers: dict[str, ProviderConfig]
    fallback_chain: tuple[RouteTarget, ...] = ()
    hardware: HardwareLimitsConfig = HardwareLimitsConfig()

    def __post_init__(self) -> None:
        if not self.default_provider.strip():
            raise ValueError("default_provider cannot be empty")
        if not self.default_model.strip():
            raise ValueError("default_model cannot be empty")
        if self.default_provider not in self.providers:
            raise ValueError(
                f"default_provider '{self.default_provider}' is not defined in providers"
            )


def resolve_api_key(api_key_env: str | None) -> str | None:
    """Resolve provider API secret strictly from the environment, never from code."""
    if not api_key_env:
        return None
    raw = os.getenv(api_key_env.strip())
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned or None


def _parse_fallback_targets(raw_targets: Any) -> tuple[RouteTarget, ...]:
    if not raw_targets:
        return ()

    targets: list[RouteTarget] = []
    for item in raw_targets:
        if isinstance(item, dict):
            provider = str(item.get("provider", "")).strip()
            model = str(item.get("model", "")).strip()
            if provider and model:
                targets.append(RouteTarget(provider=provider, model=model))
        elif isinstance(item, str) and "/" in item:
            provider, model = item.split("/", 1)
            provider = provider.strip()
            model = model.strip()
            if provider and model:
                targets.append(RouteTarget(provider=provider, model=model))
    return tuple(targets)


def _parse_model_profiles(
    raw_profiles: Any,
) -> dict[str, ModelResourceProfile]:
    if not isinstance(raw_profiles, dict):
        return {}

    profiles: dict[str, ModelResourceProfile] = {}
    for model_name, raw in raw_profiles.items():
        if not isinstance(raw, dict):
            continue
        cleaned = str(model_name).strip()
        if not cleaned:
            continue
        est_vram = raw.get("estimated_vram_mb")
        est_ram = raw.get("estimated_ram_mb")
        ctx_len = raw.get("context_length")
        quant = raw.get("quantization")
        tier = str(raw.get("tier", "standard")).strip() or "standard"
        profiles[cleaned] = ModelResourceProfile(
            model=cleaned,
            estimated_vram_mb=int(est_vram) if est_vram is not None else None,
            estimated_ram_mb=int(est_ram) if est_ram is not None else None,
            quantization=str(quant).strip() if quant is not None else None,
            context_length=int(ctx_len) if ctx_len is not None else None,
            tier=tier,
        )
    return profiles


def _parse_env_fallback_chain() -> tuple[RouteTarget, ...] | None:
    raw = os.getenv("LEON_FALLBACK_TARGETS")
    if raw is None:
        return None
    entries = [part.strip() for part in raw.split(",") if part.strip()]
    return _parse_fallback_targets(entries)


def build_default_router_config(
    settings: Settings | None = None,
) -> ModelRouterConfig:
    resolved = settings or load_settings()
    ollama_cfg = ProviderConfig(
        name="ollama",
        kind="ollama",
        enabled=True,
        is_local=True,
        base_url=resolved.ollama_base_url,
        default_model=resolved.ollama_model,
        models=(resolved.ollama_model,),
        timeout=resolved.ollama_timeout,
        max_concurrent_requests=1,
        keep_alive="5m",
    )
    return ModelRouterConfig(
        default_provider="ollama",
        default_model=resolved.ollama_model,
        providers={"ollama": ollama_cfg},
        fallback_chain=(),
        hardware=HardwareLimitsConfig(),
    )


def load_router_config(
    *,
    config_path: str | Path | None = None,
    settings: Settings | None = None,
) -> ModelRouterConfig:
    """Load router and provider configuration from YAML and apply env overrides."""
    resolved_settings = settings or load_settings()

    raw_path = config_path or os.getenv("LEON_MODELS_CONFIG")
    if raw_path:
        path = Path(raw_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
    else:
        path = DEFAULT_MODELS_CONFIG_PATH

    if not path.exists():
        return build_default_router_config(resolved_settings)

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Invalid models config format in {path}")

    hw_raw = data.get("hardware") or {}
    hardware = HardwareLimitsConfig(
        gpu_vram_gb=float(hw_raw.get("gpu_vram_gb", 6.0)),
        system_ram_gb=float(hw_raw.get("system_ram_gb", 16.0)),
        max_concurrent_local_models=int(
            hw_raw.get("max_concurrent_local_models", 1)
        ),
        max_concurrent_local_requests=int(
            hw_raw.get("max_concurrent_local_requests", 1)
        ),
        vram_headroom_mb=int(hw_raw.get("vram_headroom_mb", 256)),
        ram_headroom_mb=int(hw_raw.get("ram_headroom_mb", 1024)),
        auto_unload_on_switch=bool(hw_raw.get("auto_unload_on_switch", True)),
        enforce_resource_limits=bool(
            hw_raw.get("enforce_resource_limits", False)
        ),
    )

    providers_raw = data.get("providers") or {}
    if not isinstance(providers_raw, dict) or not providers_raw:
        return build_default_router_config(resolved_settings)

    providers: dict[str, ProviderConfig] = {}
    for name, raw in providers_raw.items():
        if not isinstance(raw, dict):
            continue

        kind = str(raw.get("kind", name)).strip().lower()
        is_local = bool(raw.get("is_local", kind == "ollama"))
        enabled = bool(raw.get("enabled", is_local))
        base_url = str(raw.get("base_url", "")).strip().rstrip("/")
        default_model = str(raw.get("default_model", "")).strip()
        timeout = float(raw.get("timeout", 180.0 if is_local else 60.0))
        connect_timeout = float(raw.get("connect_timeout", 10.0))
        write_timeout = float(raw.get("write_timeout", 30.0))
        pool_timeout = float(raw.get("pool_timeout", 10.0))
        max_connections = int(raw.get("max_connections", 10))
        max_keepalive = int(raw.get("max_keepalive_connections", 5))
        keepalive_expiry = float(raw.get("keepalive_expiry", 30.0))
        max_retries = int(raw.get("max_retries", 2))
        retry_backoff = float(raw.get("retry_backoff_seconds", 0.1))
        retry_max_backoff = float(raw.get("retry_max_backoff_seconds", 4.0))
        retry_on_timeout = bool(raw.get("retry_on_timeout", False))
        models_list = tuple(
            str(m).strip() for m in (raw.get("models") or ()) if str(m).strip()
        )
        api_key_env = (
            str(raw["api_key_env"]).strip()
            if raw.get("api_key_env")
            else None
        )
        keep_alive = (
            str(raw["keep_alive"]).strip()
            if raw.get("keep_alive") is not None
            else None
        )
        max_conc = int(
            raw.get(
                "max_concurrent_requests",
                hardware.max_concurrent_local_requests if is_local else 4,
            )
        )
        model_profiles = _parse_model_profiles(raw.get("model_profiles"))

        # Apply standard Ollama env overrides when present in Settings.
        if kind == "ollama" and name == "ollama":
            base_url = resolved_settings.ollama_base_url or base_url
            default_model = resolved_settings.ollama_model or default_model
            timeout = resolved_settings.ollama_timeout
            if default_model not in models_list:
                models_list = (default_model, *models_list)

        providers[name] = ProviderConfig(
            name=name,
            kind=kind,
            enabled=enabled,
            is_local=is_local,
            base_url=base_url,
            default_model=default_model,
            models=models_list or (default_model,),
            timeout=timeout,
            connect_timeout=connect_timeout,
            write_timeout=write_timeout,
            pool_timeout=pool_timeout,
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive,
            keepalive_expiry=keepalive_expiry,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff,
            retry_max_backoff_seconds=retry_max_backoff,
            retry_on_timeout=retry_on_timeout,
            api_key_env=api_key_env,
            max_concurrent_requests=max_conc,
            keep_alive=keep_alive,
            model_profiles=model_profiles,
        )

    default_provider = (
        os.getenv("LEON_DEFAULT_PROVIDER")
        or str(data.get("default_provider", "ollama"))
    ).strip()

    if default_provider not in providers:
        raise ValueError(
            f"Configured default_provider '{default_provider}' does not exist"
        )

    default_model_env = os.getenv("LEON_DEFAULT_MODEL")
    if default_model_env and default_model_env.strip():
        default_model = default_model_env.strip()
    elif default_provider == "ollama":
        default_model = resolved_settings.ollama_model
    else:
        default_model = str(
            data.get("default_model") or providers[default_provider].default_model
        ).strip()

    env_fallbacks = _parse_env_fallback_chain()
    fallback_chain = (
        env_fallbacks
        if env_fallbacks is not None
        else _parse_fallback_targets(data.get("fallback_chain"))
    )

    return ModelRouterConfig(
        default_provider=default_provider,
        default_model=default_model,
        providers=providers,
        fallback_chain=fallback_chain,
        hardware=hardware,
    )
