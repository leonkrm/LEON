"""External & local Integrations discovery, health, and guarded execution endpoints."""

from fastapi import APIRouter, Depends, HTTPException

from core.orchestrator.dependencies import get_integration_manager
from core.orchestrator.schemas import IntegrationExecuteRequest
from modules.integrations import (
    IntegrationConfigError,
    IntegrationManager,
    IntegrationNotFoundError,
    IntegrationPermissionError,
    IntegrationRequest,
    IntegrationResourceError,
    IntegrationResponseError,
    IntegrationTimeoutError,
    IntegrationUnavailableError,
)


router = APIRouter(tags=["integrations"])


@router.get("/api/v1/integrations")
async def list_integrations(
    manager: IntegrationManager = Depends(get_integration_manager),
):
    items = manager.list_integrations()
    return {"integrations": items, "count": len(items)}


@router.get("/api/v1/integrations/health")
async def integrations_health(
    manager: IntegrationManager = Depends(get_integration_manager),
):
    checks = await manager.health_check_all()
    return {
        "integrations": [
            {
                "integration_id": item.integration_id,
                "kind": item.kind.value,
                "status": item.status.value,
                "message": item.message,
                "latency_ms": item.latency_ms,
            }
            for item in checks
        ],
        "count": len(checks),
    }


@router.post("/api/v1/integrations/{integration_id}/execute")
async def execute_integration(
    integration_id: str,
    body: IntegrationExecuteRequest,
    manager: IntegrationManager = Depends(get_integration_manager),
):
    try:
        result = await manager.execute(
            integration_id,
            IntegrationRequest(
                operation=body.operation,
                payload=dict(body.payload),
                is_write=body.is_write,
                approved=body.approved,
            ),
        )
    except IntegrationNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except IntegrationPermissionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except IntegrationConfigError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except IntegrationResourceError as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    except IntegrationResponseError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except IntegrationUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except IntegrationTimeoutError as error:
        raise HTTPException(status_code=504, detail=str(error)) from error

    return {
        "integration_id": result.integration_id,
        "kind": result.kind.value,
        "operation": result.operation,
        "success": result.success,
        "data": result.data,
        "status_code": result.status_code,
        "latency_ms": result.latency_ms,
        "metadata": result.metadata,
    }
