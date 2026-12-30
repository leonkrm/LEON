from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import yaml

from core.config import PROJECT_ROOT, Settings, load_settings
from core.model_router.types import RouteTarget


DEFAULT_MODELS_CONFIG_PATH = PROJECT_ROOT / "configs" / "models.yaml"


@dataclass(frozen=True)
class HardwareLimitsConfig:
    """Hardware awareness metadata (baseline: RTX 4050 6 GB VRAM, 16 GB RAM)."""

    gpu_vram_gb: float = 6.0
    system_ram_gb: float = 16.0
    max_concurrent_local_models: int = 1
    max_concurrent_local_requests: int = 1

    def __post_init__(self) -> None:
        if self.gpu_vram_gb <= 0:
            raise ValueError("gpu_vram_gb must be positive")
        if self.system_ram_gb <= 0:
            raise ValueError("system_ram_gb must be positive")
        if self.max_concurrent_local_models < 1:
            raise ValueError("max_concurrent_local_models must be at least 1")
        if self.max_concurrent_local_requests < 1:
            raise ValueError("max_concurrent_local_requests must be at least 1")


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
    api_key_env: str | None = None
    max_concurrent_requests: int = 1
    keep_alive: str | None = None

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
        if self.max_concurrent_requests < 1:
            raise ValueError(
                f"Provider '{self.name}' max_concurrent_requests must be at least 1"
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
            api_key_env=api_key_env,
            max_concurrent_requests=max_conc,
            keep_alive=keep_alive,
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
