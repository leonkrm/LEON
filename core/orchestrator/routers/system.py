"""System liveness, health diagnostics, and model routing endpoints."""

from fastapi import APIRouter, Body, Depends, HTTPException, Request

from core.config import Settings
from core.model_router import (
    ModelRouter,
    ProviderDisabledError,
    ProviderNotFoundError,
)
from core.orchestrator.dependencies import (
    get_memory_service,
    get_model_router,
    get_settings,
    is_privileged_status_caller,
)
from core.orchestrator.lifespan import APP_VERSION
from core.orchestrator.schemas import ActiveModelRequest, ModelUnloadRequest
from modules.memory import MemoryService


router = APIRouter(tags=["system"])


@router.get("/")
async def root(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    if not is_privileged_status_caller(request, settings):
        return {
            "name": settings.app_name,
            "status": "running",
        }
    return {
        "name": settings.app_name,
        "env": settings.env,
        "version": APP_VERSION,
        "status": "running",
    }


@router.get("/health")
async def health(
    request: Request,
    settings: Settings = Depends(get_settings),
    model_router: ModelRouter = Depends(get_model_router),
    memory_service: MemoryService = Depends(get_memory_service),
):
    if not is_privileged_status_caller(request, settings):
        return {
            "leon_core": "running",
            "status": "ok",
        }

    memory_available = memory_service.health_check()

    if hasattr(model_router, "check_health"):
        router_health = await model_router.check_health()
        return {
            "leon_core": "running",
            "provider": router_health.default_provider,
            "provider_status": (
                "connected" if router_health.available else "unavailable"
            ),
            "model": router_health.default_model,
            "model_available": router_health.model_available,
            "providers": {
                name: {
                    "status": "connected" if info.available else "unavailable",
                    "model": info.default_model,
                    "model_available": info.model_available,
                    "is_local": info.is_local,
                    "enabled": info.enabled,
                }
                for name, info in router_health.providers.items()
            },
            "memory": "connected" if memory_available else "unavailable",
        }

    provider_available = await model_router.health()
    model_ready = (
        await model_router.model_available() if provider_available else False
    )
    active = (
        model_router.get_active_route()
        if hasattr(model_router, "get_active_route")
        else None
    )

    return {
        "leon_core": "running",
        "provider": active.provider if active is not None else "unknown",
        "provider_status": "connected" if provider_available else "unavailable",
        "model": active.model if active is not None else "unknown",
        "model_available": model_ready,
        "memory": "connected" if memory_available else "unavailable",
    }


@router.get("/api/v1/models")
async def list_models(
    model_router: ModelRouter = Depends(get_model_router),
):
    active = model_router.get_active_route()
    providers_info: dict[str, dict[str, object]] = {}
    for name in model_router.list_providers():
        cfg = model_router.config.providers.get(name)
        providers_info[name] = {
            "enabled": cfg.enabled if cfg is not None else True,
            "is_local": cfg.is_local if cfg is not None else False,
            "default_model": cfg.default_model if cfg is not None else None,
            "models": list(cfg.models) if cfg is not None else [],
        }

    return {
        "active_provider": active.provider,
        "active_model": active.model,
        "providers": providers_info,
    }


@router.put("/api/v1/models/active")
async def set_active_model(
    payload: ActiveModelRequest,
    model_router: ModelRouter = Depends(get_model_router),
):
    try:
        route = model_router.set_active_model(
            payload.model,
            provider=payload.provider,
        )
    except (ProviderNotFoundError, ProviderDisabledError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "active_provider": route.provider,
        "active_model": route.model,
        "status": "updated",
    }


@router.get("/api/v1/models/runtime")
async def get_models_runtime(
    model_router: ModelRouter = Depends(get_model_router),
):
    return await model_router.get_runtime_status()


@router.post("/api/v1/models/unload")
async def unload_local_models(
    payload: ModelUnloadRequest | None = Body(default=None),
    model_router: ModelRouter = Depends(get_model_router),
):
    unloaded = await model_router.unload_local_models(
        provider=payload.provider if payload else None,
        model=payload.model if payload else None,
    )
    return {
        "unloaded": unloaded,
        "count": len(unloaded),
        "status": "ok",
    }
