from collections.abc import AsyncIterator, Callable
import logging
from typing import Any

from core.config import Settings
from core.hardware import HardwareMemorySnapshot
from core.model_router.config import (
    HardwareLimitsConfig,
    ModelRouterConfig,
    ProviderConfig,
    build_default_router_config,
    load_router_config,
)
from core.model_router.errors import (
    FallbackExhaustedError,
    InvalidProviderResponseError,
    ModelNotFoundError,
    ModelRouterError,
    ProviderAPIError,
    ProviderConnectionError,
    ProviderDisabledError,
    ProviderNotFoundError,
    ProviderTimeoutError,
    ResourceBudgetError,
)
from core.model_router.ollama_client import OllamaClient, OllamaError
from core.model_router.provider import AIProvider
from core.model_router.providers import OllamaProvider, OpenAICompatibleProvider
from core.model_router.resource_manager import ResourceAwareSelector
from core.model_router.types import (
    ModelResourceProfile,
    ModelResponse,
    ModelStreamChunk,
    ProviderHealth,
    ResourceAssessment,
    RouteTarget,
    RouterHealth,
    RunningModelInfo,
)


logger = logging.getLogger(__name__)

_RECOVERABLE_ERRORS = (
    ProviderTimeoutError,
    ProviderConnectionError,
    ProviderAPIError,
    ModelNotFoundError,
    InvalidProviderResponseError,
    ProviderDisabledError,
    ResourceBudgetError,
    OllamaError,
)


def _create_provider_from_config(
    provider_cfg: ProviderConfig,
    *,
    hardware: HardwareLimitsConfig,
) -> AIProvider:
    if provider_cfg.kind == "ollama":
        return OllamaProvider(
            config=provider_cfg,
            auto_unload_on_switch=(
                hardware.auto_unload_on_switch
                and hardware.max_concurrent_local_models == 1
            ),
        )
    if provider_cfg.kind == "openai_compatible":
        return OpenAICompatibleProvider(config=provider_cfg)

    raise ProviderNotFoundError(
        f"Unsupported provider kind '{provider_cfg.kind}' for '{provider_cfg.name}'"
    )


class ModelRouter:
    """Extensible Hybrid Model Router for local and cloud AI providers."""

    def __init__(
        self,
        *,
        ollama_client: OllamaClient | None = None,
        settings: Settings | None = None,
        config: ModelRouterConfig | None = None,
        providers: dict[str, AIProvider] | None = None,
        snapshot_provider: Callable[[], HardwareMemorySnapshot] | None = None,
    ):
        self._providers: dict[str, AIProvider] = {}
        self._resource_selector = ResourceAwareSelector(
            snapshot_provider=snapshot_provider,
        )

        if ollama_client is not None:
            ollama_provider = OllamaProvider(client=ollama_client)
            self._providers["ollama"] = ollama_provider
            self.config = config or ModelRouterConfig(
                default_provider="ollama",
                default_model=ollama_client.model,
                providers={
                    "ollama": ProviderConfig(
                        name="ollama",
                        kind="ollama",
                        enabled=True,
                        is_local=True,
                        base_url=ollama_client.base_url,
                        default_model=ollama_client.model,
                        models=(ollama_client.model,),
                        timeout=ollama_client.timeout,
                        max_concurrent_requests=1,
                    )
                },
                fallback_chain=(),
            )
            self._active_provider = self.config.default_provider
            self._active_model = self.config.default_model
            self.ollama: OllamaClient | None = ollama_client
            return

        if providers is not None:
            if not providers:
                raise ValueError("providers mapping cannot be empty")
            for name, provider in providers.items():
                self._providers[name] = provider

            if config is not None:
                self.config = config
            else:
                first_name = next(iter(providers))
                first_provider = providers[first_name]
                self.config = ModelRouterConfig(
                    default_provider=first_name,
                    default_model=first_provider.default_model,
                    providers={
                        name: ProviderConfig(
                            name=name,
                            kind="ollama" if prov.is_local else "openai_compatible",
                            enabled=True,
                            is_local=prov.is_local,
                            base_url="http://127.0.0.1:11434"
                            if prov.is_local
                            else "https://example.invalid/v1",
                            default_model=prov.default_model,
                            models=(prov.default_model,),
                        )
                        for name, prov in providers.items()
                    },
                )
        else:
            self.config = (
                config
                if config is not None
                else (
                    load_router_config(settings=settings)
                    if settings is not None
                    else build_default_router_config()
                )
            )
            for name, prov_cfg in self.config.providers.items():
                self._providers[name] = _create_provider_from_config(
                    prov_cfg,
                    hardware=self.config.hardware,
                )

        self._active_provider = self.config.default_provider
        self._active_model = self.config.default_model

        ollama_prov = self._providers.get("ollama")
        self.ollama = (
            ollama_prov._client
            if isinstance(ollama_prov, OllamaProvider)
            else None
        )

    def register_provider(self, provider: AIProvider) -> None:
        self._providers[provider.name] = provider

    def list_providers(self) -> list[str]:
        return list(self._providers.keys())

    def get_active_route(self) -> RouteTarget:
        return RouteTarget(
            provider=self._active_provider,
            model=self._active_model,
        )

    def get_provider(self, provider_name: str) -> AIProvider:
        cleaned = provider_name.strip()
        if cleaned not in self._providers:
            raise ProviderNotFoundError(
                f"Unknown AI provider: '{cleaned}'"
            )

        provider_cfg = self.config.providers.get(cleaned)
        if provider_cfg is not None and not provider_cfg.enabled:
            raise ProviderDisabledError(
                f"AI provider '{cleaned}' is disabled"
            )

        return self._providers[cleaned]

    def _parse_route(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> RouteTarget:
        resolved_provider = provider.strip() if provider else None
        resolved_model = model.strip() if model else None

        if (
            resolved_provider is None
            and resolved_model is not None
            and "/" in resolved_model
        ):
            candidate_provider, candidate_model = resolved_model.split("/", 1)
            candidate_provider = candidate_provider.strip()
            candidate_model = candidate_model.strip()
            if candidate_provider in self._providers and candidate_model:
                resolved_provider = candidate_provider
                resolved_model = candidate_model

        if resolved_provider is None:
            resolved_provider = self._active_provider

        target_provider = self.get_provider(resolved_provider)

        if resolved_model is None:
            resolved_model = (
                self._active_model
                if resolved_provider == self._active_provider
                else target_provider.default_model
            )

        return RouteTarget(provider=resolved_provider, model=resolved_model)

    def set_active_model(
        self,
        model: str,
        *,
        provider: str | None = None,
    ) -> RouteTarget:
        cleaned_model = model.strip()
        if not cleaned_model:
            raise ValueError("Model name cannot be empty")

        route = self._parse_route(provider=provider, model=cleaned_model)
        self._active_provider = route.provider
        self._active_model = route.model
        return route

    def _active_loaded_local_model(self, provider_name: str) -> str | None:
        prov = self._providers.get(provider_name)
        if isinstance(prov, OllamaProvider):
            return prov.active_loaded_model
        return getattr(prov, "active_loaded_model", None)

    def _reclaimable_vram_mb(self, provider_name: str) -> int:
        if not self.config.hardware.auto_unload_on_switch:
            return 0
        loaded = self._active_loaded_local_model(provider_name)
        if not loaded:
            return 0
        prov_cfg = self.config.providers.get(provider_name)
        if prov_cfg is None:
            return 0
        profile = prov_cfg.model_profiles.get(loaded)
        if profile is not None and profile.estimated_vram_mb is not None:
            return profile.estimated_vram_mb
        return 0

    def assess_route_resources(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        snapshot: HardwareMemorySnapshot | None = None,
    ) -> ResourceAssessment:
        route = self._parse_route(provider=provider, model=model)
        return self._resource_selector.assess_route(
            route,
            config=self.config,
            active_loaded_model=self._active_loaded_local_model(route.provider),
            reclaimable_vram_mb=self._reclaimable_vram_mb(route.provider),
            snapshot=snapshot,
        )

    def select_resource_aware_route(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        allow_downgrade: bool = True,
        snapshot: HardwareMemorySnapshot | None = None,
    ) -> ResourceAssessment:
        primary = self._parse_route(provider=provider, model=model)
        return self._resource_selector.select_route(
            primary,
            config=self.config,
            active_loaded_model=self._active_loaded_local_model(primary.provider),
            reclaimable_vram_mb=self._reclaimable_vram_mb(primary.provider),
            allow_downgrade=allow_downgrade,
            snapshot=snapshot,
        )

    async def unload_local_models(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> list[str]:
        """Unload local GPU-resident models (`keep_alive: 0`) to release VRAM."""
        unloaded: list[str] = []
        targets = (
            [provider.strip()]
            if provider
            else [name for name, prov in self._providers.items() if prov.is_local]
        )

        for name in targets:
            prov = self._providers.get(name)
            if prov is None or not prov.is_local:
                continue
            if model and hasattr(prov, "unload_model"):
                ok = await prov.unload_model(model)
                if ok:
                    unloaded.append(f"{name}/{model}")
            elif hasattr(prov, "unload_all_models"):
                for released in await prov.unload_all_models():
                    unloaded.append(f"{name}/{released}")
            elif hasattr(prov, "unload_model"):
                active = getattr(prov, "active_loaded_model", None) or prov.default_model
                if await prov.unload_model(active):
                    unloaded.append(f"{name}/{active}")

        return unloaded

    async def prepare_for_external_gpu_workload(
        self,
        *,
        reason: str = "external_gpu",
        exclude_model: str | None = None,
    ) -> list[str]:
        """Release local LLM VRAM before a competing GPU workload (e.g. VLM)."""
        if self.config.hardware.max_concurrent_local_models > 1:
            return []

        unloaded: list[str] = []
        for name, prov in self._providers.items():
            if not prov.is_local:
                continue
            loaded = getattr(prov, "active_loaded_model", None)
            if loaded and exclude_model and loaded == exclude_model:
                continue
            if hasattr(prov, "unload_all_models"):
                if loaded is not None or hasattr(prov, "list_running_models"):
                    running = (
                        await prov.list_running_models()
                        if hasattr(prov, "list_running_models")
                        else []
                    )
                    need_unload = (
                        loaded is not None
                        or any(r.name != exclude_model for r in running)
                    )
                    if need_unload:
                        logger.info(
                            "Releasing local VRAM on provider '%s' for %s",
                            name,
                            reason,
                        )
                        for released in await prov.unload_all_models():
                            unloaded.append(f"{name}/{released}")
        return unloaded

    async def get_runtime_status(self) -> dict[str, Any]:
        """Return live hardware RAM/VRAM snapshot, active route, and loaded GPU models."""
        snap = self._resource_selector.snapshot()
        active = self.get_active_route()
        running_by_provider: dict[str, list[dict[str, Any]]] = {}

        for name, prov in self._providers.items():
            if not prov.is_local or not hasattr(prov, "list_running_models"):
                continue
            models_running: list[RunningModelInfo] = await prov.list_running_models()
            running_by_provider[name] = [
                {
                    "name": item.name,
                    "size_bytes": item.size_bytes,
                    "size_vram_bytes": item.size_vram_bytes,
                    "size_vram_mb": item.size_vram_mb,
                    "expires_at": item.expires_at,
                }
                for item in models_running
            ]

        hw = self.config.hardware
        profiles_out: dict[str, dict[str, dict[str, Any]]] = {}
        for pname, pcfg in self.config.providers.items():
            if pcfg.model_profiles:
                profiles_out[pname] = {
                    mname: {
                        "estimated_vram_mb": prof.estimated_vram_mb,
                        "estimated_ram_mb": prof.estimated_ram_mb,
                        "quantization": prof.quantization,
                        "context_length": prof.context_length,
                        "tier": prof.tier,
                    }
                    for mname, prof in pcfg.model_profiles.items()
                }

        active_assessment = self.assess_route_resources(snapshot=snap)
        return {
            "active_provider": active.provider,
            "active_model": active.model,
            "hardware": {
                "available_ram_mb": snap.available_ram_mb,
                "total_ram_mb": snap.total_ram_mb,
                "free_vram_mb": snap.free_vram_mb,
                "gpu_vram_gb": hw.gpu_vram_gb,
                "system_ram_gb": hw.system_ram_gb,
                "max_concurrent_local_models": hw.max_concurrent_local_models,
                "max_concurrent_local_requests": hw.max_concurrent_local_requests,
                "auto_unload_on_switch": hw.auto_unload_on_switch,
                "enforce_resource_limits": hw.enforce_resource_limits,
            },
            "active_route_assessment": {
                "fits_budget": active_assessment.fits_budget,
                "required_ram_mb": active_assessment.required_ram_mb,
                "required_vram_mb": active_assessment.required_vram_mb,
                "reason": active_assessment.reason,
            },
            "running_local_models": running_by_provider,
            "model_profiles": profiles_out,
        }

    def _build_candidate_routes(
        self,
        primary: RouteTarget,
        *,
        allow_fallback: bool,
    ) -> list[RouteTarget]:
        candidates = [primary]
        if not allow_fallback:
            return candidates

        seen = {(primary.provider, primary.model)}
        for fallback in self.config.fallback_chain:
            key = (fallback.provider, fallback.model)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(fallback)

        return candidates

    def _resolve_execution_route(
        self,
        primary: RouteTarget,
        *,
        allow_fallback: bool,
        resource_aware: bool | None,
    ) -> tuple[RouteTarget, RouteTarget | None]:
        should_check = (
            resource_aware
            if resource_aware is not None
            else self.config.hardware.enforce_resource_limits
        )
        if not should_check:
            return primary, None

        assessment = self._resource_selector.select_route(
            primary,
            config=self.config,
            active_loaded_model=self._active_loaded_local_model(primary.provider),
            reclaimable_vram_mb=self._reclaimable_vram_mb(primary.provider),
            allow_downgrade=allow_fallback,
        )
        if not assessment.fits_budget:
            raise ResourceBudgetError(
                f"Model route '{primary.provider}/{primary.model}' exceeds "
                f"hardware budget: {assessment.reason}"
            )
        if assessment.downgraded_from is not None:
            logger.warning(
                "Resource-aware routing switched %s/%s -> %s/%s (%s)",
                primary.provider,
                primary.model,
                assessment.route.provider,
                assessment.route.model,
                assessment.reason,
            )
        return assessment.route, assessment.downgraded_from

    @staticmethod
    def _apply_language_instruction(
        messages: list[dict[str, str]],
        language_instruction: str | None,
    ) -> list[dict[str, str]]:
        if not language_instruction or not language_instruction.strip():
            return messages

        directive = language_instruction.strip()
        updated = [dict(message) for message in messages]

        if updated and updated[0].get("role") == "system":
            existing = updated[0].get("content", "")
            if directive not in existing:
                updated[0]["content"] = (
                    f"{existing}\n\n{directive}" if existing else directive
                )
            return updated

        return [{"role": "system", "content": directive}, *updated]

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        provider: str | None = None,
        timeout: float | None = None,
        allow_fallback: bool = True,
        language_instruction: str | None = None,
        resource_aware: bool | None = None,
    ) -> ModelResponse:
        primary = self._parse_route(provider=provider, model=model)
        effective_primary, downgraded_from = self._resolve_execution_route(
            primary,
            allow_fallback=allow_fallback,
            resource_aware=resource_aware,
        )
        candidates = self._build_candidate_routes(
            effective_primary,
            allow_fallback=allow_fallback,
        )
        prepared_messages = self._apply_language_instruction(
            messages,
            language_instruction,
        )

        attempts: list[tuple[str, str, str]] = []
        last_error: ModelRouterError | None = None

        for index, route in enumerate(candidates):
            is_fallback = index > 0 or downgraded_from is not None
            try:
                target_provider = self.get_provider(route.provider)
                response = await target_provider.generate(
                    prepared_messages,
                    model=route.model,
                    timeout=timeout,
                )
            except _RECOVERABLE_ERRORS as error:
                attempts.append((route.provider, route.model, str(error)))
                last_error = error
                logger.warning(
                    "Route %s/%s failed (%s)%s",
                    route.provider,
                    route.model,
                    error,
                    "; trying next fallback"
                    if index + 1 < len(candidates)
                    else "",
                )
                continue

            if is_fallback:
                return ModelResponse(
                    model=response.model,
                    provider=response.provider,
                    content=response.content,
                    finish_reason=response.finish_reason,
                    usage=response.usage,
                    latency_ms=response.latency_ms,
                    fallback_used=True,
                    requested_model=primary.model,
                )

            return response

        if len(candidates) > 1:
            summary = "; ".join(
                f"{prov}/{mod}: {reason}" for prov, mod, reason in attempts
            )
            raise FallbackExhaustedError(
                f"All model routes failed ({summary})",
                attempts=tuple(attempts),
            ) from last_error

        assert last_error is not None
        raise last_error

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        provider: str | None = None,
        timeout: float | None = None,
        allow_fallback: bool = True,
        language_instruction: str | None = None,
        resource_aware: bool | None = None,
    ) -> AsyncIterator[ModelStreamChunk]:
        primary = self._parse_route(provider=provider, model=model)
        effective_primary, downgraded_from = self._resolve_execution_route(
            primary,
            allow_fallback=allow_fallback,
            resource_aware=resource_aware,
        )
        candidates = self._build_candidate_routes(
            effective_primary,
            allow_fallback=allow_fallback,
        )
        prepared_messages = self._apply_language_instruction(
            messages,
            language_instruction,
        )

        attempts: list[tuple[str, str, str]] = []
        last_error: ModelRouterError | None = None

        for index, route in enumerate(candidates):
            is_fallback = index > 0 or downgraded_from is not None
            emitted_any = False
            try:
                target_provider = self.get_provider(route.provider)
                async for chunk in target_provider.stream(
                    prepared_messages,
                    model=route.model,
                    timeout=timeout,
                ):
                    emitted_any = True
                    if is_fallback:
                        yield ModelStreamChunk(
                            model=chunk.model,
                            provider=chunk.provider,
                            delta=chunk.delta,
                            done=chunk.done,
                            finish_reason=chunk.finish_reason,
                            fallback_used=True,
                        )
                    else:
                        yield chunk
                return
            except _RECOVERABLE_ERRORS as error:
                if emitted_any:
                    # Do not splice chunks from two different models mid-stream.
                    raise
                attempts.append((route.provider, route.model, str(error)))
                last_error = error
                logger.warning(
                    "Stream route %s/%s failed before first chunk (%s)",
                    route.provider,
                    route.model,
                    error,
                )
                continue

        if len(candidates) > 1:
            summary = "; ".join(
                f"{prov}/{mod}: {reason}" for prov, mod, reason in attempts
            )
            raise FallbackExhaustedError(
                f"All streaming model routes failed ({summary})",
                attempts=tuple(attempts),
            ) from last_error

        assert last_error is not None
        raise last_error

    async def health(self, provider: str | None = None) -> bool:
        target_name = provider.strip() if provider else self._active_provider
        try:
            target = self.get_provider(target_name)
        except ModelRouterError:
            return False
        return await target.health()

    async def model_available(
        self,
        model: str | None = None,
        *,
        provider: str | None = None,
    ) -> bool:
        try:
            route = self._parse_route(provider=provider, model=model)
            target = self.get_provider(route.provider)
        except ModelRouterError:
            return False
        return await target.model_available(route.model)

    async def check_health(self) -> RouterHealth:
        providers_status: dict[str, ProviderHealth] = {}

        for name, prov in self._providers.items():
            cfg = self.config.providers.get(name)
            enabled = cfg.enabled if cfg is not None else True
            target_model = (
                self._active_model
                if name == self._active_provider
                else prov.default_model
            )

            if not enabled:
                providers_status[name] = ProviderHealth(
                    provider=name,
                    available=False,
                    default_model=target_model,
                    model_available=False,
                    is_local=prov.is_local,
                    enabled=False,
                    detail="disabled",
                )
                continue

            is_healthy = await prov.health()
            has_model = (
                await prov.model_available(target_model)
                if is_healthy
                else False
            )
            providers_status[name] = ProviderHealth(
                provider=name,
                available=is_healthy,
                default_model=target_model,
                model_available=has_model,
                is_local=prov.is_local,
                enabled=True,
            )

        active = providers_status.get(self._active_provider)
        return RouterHealth(
            default_provider=self._active_provider,
            default_model=self._active_model,
            available=active.available if active is not None else False,
            model_available=active.model_available if active is not None else False,
            providers=providers_status,
        )

    async def aclose(self) -> None:
        for provider in self._providers.values():
            await provider.aclose()


__all__ = [
    "AIProvider",
    "FallbackExhaustedError",
    "HardwareLimitsConfig",
    "InvalidProviderResponseError",
    "ModelNotFoundError",
    "ModelResourceProfile",
    "ModelResponse",
    "ModelRouter",
    "ModelRouterConfig",
    "ModelRouterError",
    "ModelStreamChunk",
    "OllamaClient",
    "OllamaError",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "ProviderAPIError",
    "ProviderConfig",
    "ProviderConnectionError",
    "ProviderDisabledError",
    "ProviderHealth",
    "ProviderNotFoundError",
    "ProviderTimeoutError",
    "ResourceAssessment",
    "ResourceAwareSelector",
    "ResourceBudgetError",
    "RouteTarget",
    "RouterHealth",
    "RunningModelInfo",
]
