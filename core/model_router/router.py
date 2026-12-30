from collections.abc import AsyncIterator
import logging

from core.config import Settings
from core.model_router.config import (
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
)
from core.model_router.ollama_client import OllamaClient, OllamaError
from core.model_router.provider import AIProvider
from core.model_router.providers import OllamaProvider, OpenAICompatibleProvider
from core.model_router.types import (
    ModelResponse,
    ModelStreamChunk,
    ProviderHealth,
    RouteTarget,
    RouterHealth,
)


logger = logging.getLogger(__name__)

_RECOVERABLE_ERRORS = (
    ProviderTimeoutError,
    ProviderConnectionError,
    ProviderAPIError,
    ModelNotFoundError,
    InvalidProviderResponseError,
    ProviderDisabledError,
    OllamaError,
)


def _create_provider_from_config(provider_cfg: ProviderConfig) -> AIProvider:
    if provider_cfg.kind == "ollama":
        return OllamaProvider(config=provider_cfg)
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
    ):
        self._providers: dict[str, AIProvider] = {}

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
                self._providers[name] = _create_provider_from_config(prov_cfg)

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
    ) -> ModelResponse:
        primary = self._parse_route(provider=provider, model=model)
        candidates = self._build_candidate_routes(
            primary,
            allow_fallback=allow_fallback,
        )
        prepared_messages = self._apply_language_instruction(
            messages,
            language_instruction,
        )

        attempts: list[tuple[str, str, str]] = []
        last_error: ModelRouterError | None = None

        for index, route in enumerate(candidates):
            is_fallback = index > 0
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
    ) -> AsyncIterator[ModelStreamChunk]:
        primary = self._parse_route(provider=provider, model=model)
        candidates = self._build_candidate_routes(
            primary,
            allow_fallback=allow_fallback,
        )
        prepared_messages = self._apply_language_instruction(
            messages,
            language_instruction,
        )

        attempts: list[tuple[str, str, str]] = []
        last_error: ModelRouterError | None = None

        for index, route in enumerate(candidates):
            is_fallback = index > 0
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
    "InvalidProviderResponseError",
    "ModelNotFoundError",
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
    "RouteTarget",
    "RouterHealth",
]
