"""Hardware-aware model route selection using live RAM and GPU VRAM budgets."""

from collections.abc import Callable

from core.hardware import HardwareMemorySnapshot, read_hardware_snapshot
from core.model_router.config import ModelRouterConfig, ProviderConfig
from core.model_router.types import (
    ModelResourceProfile,
    ResourceAssessment,
    RouteTarget,
)


class ResourceAwareSelector:
    """Evaluates whether local models fit live RAM/VRAM and recommends lighter routes."""

    def __init__(
        self,
        *,
        snapshot_provider: Callable[[], HardwareMemorySnapshot] | None = None,
    ) -> None:
        self._snapshot_provider = snapshot_provider or read_hardware_snapshot

    def snapshot(self) -> HardwareMemorySnapshot:
        return self._snapshot_provider()

    @staticmethod
    def _lookup_profile(
        provider_cfg: ProviderConfig | None,
        model: str,
    ) -> ModelResourceProfile | None:
        if provider_cfg is None:
            return None
        profile = provider_cfg.model_profiles.get(model)
        if profile is not None:
            return profile
        if ":" not in model:
            return provider_cfg.model_profiles.get(f"{model}:latest")
        return None

    def assess_route(
        self,
        route: RouteTarget,
        *,
        config: ModelRouterConfig,
        active_loaded_model: str | None = None,
        reclaimable_vram_mb: int = 0,
        snapshot: HardwareMemorySnapshot | None = None,
    ) -> ResourceAssessment:
        snap = snapshot or self.snapshot()
        provider_cfg = config.providers.get(route.provider)

        # Cloud / remote providers do not consume local GPU VRAM or model RAM.
        if provider_cfg is not None and not provider_cfg.is_local:
            return ResourceAssessment(
                fits_budget=True,
                route=route,
                available_ram_mb=snap.available_ram_mb,
                free_vram_mb=snap.free_vram_mb,
                required_ram_mb=0,
                required_vram_mb=0,
                reason="remote provider requires no local GPU/RAM budget",
            )

        profile = self._lookup_profile(provider_cfg, route.model)
        if profile is None:
            return ResourceAssessment(
                fits_budget=True,
                route=route,
                available_ram_mb=snap.available_ram_mb,
                free_vram_mb=snap.free_vram_mb,
                required_ram_mb=None,
                required_vram_mb=None,
                reason="no explicit resource profile configured for model",
            )

        hw = config.hardware
        required_ram = (
            profile.estimated_ram_mb + hw.ram_headroom_mb
            if profile.estimated_ram_mb is not None
            else None
        )
        required_vram = (
            profile.estimated_vram_mb + hw.vram_headroom_mb
            if profile.estimated_vram_mb is not None
            else None
        )

        # Already-loaded model is already resident in GPU VRAM.
        same_loaded_model = (
            active_loaded_model is not None
            and active_loaded_model == route.model
        )

        if (
            required_ram is not None
            and snap.available_ram_mb is not None
            and not same_loaded_model
            and snap.available_ram_mb < required_ram
        ):
            return ResourceAssessment(
                fits_budget=False,
                route=route,
                available_ram_mb=snap.available_ram_mb,
                free_vram_mb=snap.free_vram_mb,
                required_ram_mb=required_ram,
                required_vram_mb=required_vram,
                reason=(
                    f"insufficient available RAM ({snap.available_ram_mb} MB free, "
                    f"requires {required_ram} MB incl. headroom)"
                ),
            )

        if (
            required_vram is not None
            and snap.free_vram_mb is not None
            and not same_loaded_model
        ):
            effective_vram = snap.free_vram_mb + max(0, reclaimable_vram_mb)
            if effective_vram < required_vram:
                return ResourceAssessment(
                    fits_budget=False,
                    route=route,
                    available_ram_mb=snap.available_ram_mb,
                    free_vram_mb=snap.free_vram_mb,
                    required_ram_mb=required_ram,
                    required_vram_mb=required_vram,
                    reason=(
                        f"insufficient GPU VRAM ({effective_vram} MB effective free, "
                        f"requires {required_vram} MB incl. headroom)"
                    ),
                )

        return ResourceAssessment(
            fits_budget=True,
            route=route,
            available_ram_mb=snap.available_ram_mb,
            free_vram_mb=snap.free_vram_mb,
            required_ram_mb=required_ram,
            required_vram_mb=required_vram,
            reason=(
                "model already resident in VRAM"
                if same_loaded_model
                else "within live RAM and GPU VRAM budget"
            ),
        )

    def select_route(
        self,
        primary: RouteTarget,
        *,
        config: ModelRouterConfig,
        active_loaded_model: str | None = None,
        reclaimable_vram_mb: int = 0,
        allow_downgrade: bool = True,
        snapshot: HardwareMemorySnapshot | None = None,
    ) -> ResourceAssessment:
        snap = snapshot or self.snapshot()
        primary_assessment = self.assess_route(
            primary,
            config=config,
            active_loaded_model=active_loaded_model,
            reclaimable_vram_mb=reclaimable_vram_mb,
            snapshot=snap,
        )
        if primary_assessment.fits_budget or not allow_downgrade:
            return primary_assessment

        # 1. Try smaller configured models on the same local provider first (stay local-first)
        provider_cfg = config.providers.get(primary.provider)
        if provider_cfg is not None and provider_cfg.is_local:
            alternatives: list[tuple[int, str]] = []
            for candidate_model in provider_cfg.models:
                if candidate_model == primary.model:
                    continue
                profile = self._lookup_profile(provider_cfg, candidate_model)
                est_vram = (
                    profile.estimated_vram_mb
                    if profile and profile.estimated_vram_mb is not None
                    else 10**9
                )
                alternatives.append((est_vram, candidate_model))

            # Prefer the largest alternative that still fits, or smallest footprint first
            for _, candidate_model in sorted(alternatives, key=lambda item: item[0]):
                candidate_route = RouteTarget(
                    provider=primary.provider,
                    model=candidate_model,
                )
                cand_assess = self.assess_route(
                    candidate_route,
                    config=config,
                    active_loaded_model=active_loaded_model,
                    reclaimable_vram_mb=reclaimable_vram_mb,
                    snapshot=snap,
                )
                if cand_assess.fits_budget:
                    return ResourceAssessment(
                        fits_budget=True,
                        route=candidate_route,
                        available_ram_mb=cand_assess.available_ram_mb,
                        free_vram_mb=cand_assess.free_vram_mb,
                        required_ram_mb=cand_assess.required_ram_mb,
                        required_vram_mb=cand_assess.required_vram_mb,
                        reason=(
                            f"downgraded from {primary.provider}/{primary.model} "
                            f"({primary_assessment.reason}) to lighter local model"
                        ),
                        downgraded_from=primary,
                    )

        # 2. Try explicitly enabled fallback routes (never enabling disabled cloud providers)
        for fallback in config.fallback_chain:
            if fallback == primary:
                continue
            fb_cfg = config.providers.get(fallback.provider)
            if fb_cfg is None or not fb_cfg.enabled:
                continue
            fb_assess = self.assess_route(
                fallback,
                config=config,
                active_loaded_model=active_loaded_model,
                reclaimable_vram_mb=reclaimable_vram_mb,
                snapshot=snap,
            )
            if fb_assess.fits_budget:
                return ResourceAssessment(
                    fits_budget=True,
                    route=fallback,
                    available_ram_mb=fb_assess.available_ram_mb,
                    free_vram_mb=fb_assess.free_vram_mb,
                    required_ram_mb=fb_assess.required_ram_mb,
                    required_vram_mb=fb_assess.required_vram_mb,
                    reason=(
                        f"routed from {primary.provider}/{primary.model} "
                        f"({primary_assessment.reason}) to enabled fallback"
                    ),
                    downgraded_from=primary,
                )

        return primary_assessment
