"""System Reliability: SQLite integrity checks, backups, verification, and restore."""

from fastapi import APIRouter, Body, Depends, HTTPException, Request

from core.config import Settings
from core.orchestrator.dependencies import get_backup_manager, get_settings
from core.orchestrator.lifespan import rebuild_storage_dependent_services
from core.orchestrator.schemas import BackupCreateRequest
from core.orchestrator.serializers import serialize_manifest
from core.reliability import (
    BackupError,
    BackupIntegrityError,
    BackupNotFoundError,
    DatabaseBackupManager,
    check_database_integrity,
)
from modules.knowledge import KnowledgeService
from modules.memory import MemoryService


router = APIRouter(tags=["reliability"])


@router.get("/api/v1/system/integrity")
async def system_database_integrity(
    settings: Settings = Depends(get_settings),
):
    memory_report = check_database_integrity(settings.resolved_memory_db_path)
    knowledge_report = check_database_integrity(
        settings.resolved_knowledge_db_path
    )
    return {
        "healthy": memory_report.healthy and knowledge_report.healthy,
        "databases": {
            "memory": {
                "exists": memory_report.exists,
                "healthy": memory_report.healthy,
                "detail": memory_report.detail,
            },
            "knowledge": {
                "exists": knowledge_report.exists,
                "healthy": knowledge_report.healthy,
                "detail": knowledge_report.detail,
            },
        },
    }


@router.post("/api/v1/system/backups", status_code=201)
async def create_system_backup(
    payload: BackupCreateRequest | None = Body(default=None),
    settings: Settings = Depends(get_settings),
    backup_manager: DatabaseBackupManager = Depends(get_backup_manager),
):
    try:
        manifest = backup_manager.create_backup(
            {
                "memory": settings.resolved_memory_db_path,
                "knowledge": settings.resolved_knowledge_db_path,
            },
            label=payload.label if payload else None,
        )
    except BackupIntegrityError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except BackupError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    return serialize_manifest(manifest)


@router.get("/api/v1/system/backups")
async def list_system_backups(
    backup_manager: DatabaseBackupManager = Depends(get_backup_manager),
):
    manifests = backup_manager.list_backups()
    return {
        "backups": [serialize_manifest(m) for m in manifests],
        "count": len(manifests),
    }


@router.post("/api/v1/system/backups/{backup_id}/verify")
async def verify_system_backup(
    backup_id: str,
    backup_manager: DatabaseBackupManager = Depends(get_backup_manager),
):
    try:
        manifest = backup_manager.verify_backup(backup_id)
    except BackupNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except BackupIntegrityError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except BackupError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {"valid": True, **serialize_manifest(manifest)}


@router.post("/api/v1/system/backups/{backup_id}/restore")
async def restore_system_backup(
    backup_id: str,
    request: Request,
    settings: Settings = Depends(get_settings),
    backup_manager: DatabaseBackupManager = Depends(get_backup_manager),
):
    # Verify backup BEFORE closing live services
    try:
        backup_manager.verify_backup(backup_id)
    except BackupNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except BackupIntegrityError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except BackupError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    app_state = request.app.state
    old_memory: MemoryService | None = getattr(app_state, "memory_service", None)
    old_knowledge: KnowledgeService | None = getattr(
        app_state, "knowledge_service", None
    )

    if old_memory is not None:
        old_memory.close()
    if old_knowledge is not None:
        old_knowledge.close()

    try:
        outcome = backup_manager.restore_backup(
            backup_id,
            {
                "memory": settings.resolved_memory_db_path,
                "knowledge": settings.resolved_knowledge_db_path,
            },
            quarantine_existing=True,
        )
    except BackupIntegrityError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except BackupError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    rebuild_storage_dependent_services(app_state, settings)
    return {"status": "restored", **outcome}
