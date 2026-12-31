"""Autonomous Agent execution, approval workflow, and kill-switch endpoints."""

from fastapi import APIRouter, Body, Depends, HTTPException

from core.orchestrator.dependencies import get_agent_orchestrator
from core.orchestrator.schemas import (
    AgentDisableRequest,
    AgentTaskCreateRequest,
    ApprovalDecisionRequest,
)
from core.orchestrator.serializers import (
    serialize_approval,
    serialize_task_state,
)
from modules.agent import (
    AgentDisabledError,
    AgentOrchestrator,
    ForbiddenActionError,
    PlanValidationError,
    TaskNotFoundError,
)


router = APIRouter(tags=["agents"])


@router.get("/api/v1/agents")
async def list_agents(
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    return {
        "agents": [
            {
                "name": agent.name,
                "description": agent.description,
                "allowed_tools": sorted(agent.allowed_tools),
            }
            for agent in orchestrator.list_agents()
        ],
        "tools": [
            {
                "name": spec.name,
                "description": spec.description,
                "access_mode": spec.access_mode.value,
                "requires_confirmation": spec.requires_confirmation,
            }
            for spec in orchestrator.registry.list_tools()
        ],
    }


@router.post("/api/v1/agents/tasks", status_code=201)
async def run_agent_task(
    payload: AgentTaskCreateRequest,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    steps_payload = (
        [step.model_dump(exclude_none=True) for step in payload.steps]
        if payload.steps is not None
        else None
    )
    try:
        state = await orchestrator.run_task(
            payload.goal,
            agent_name=payload.agent_name,
            steps=steps_payload,
        )
    except AgentDisabledError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ForbiddenActionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except PlanValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return serialize_task_state(state)


@router.get("/api/v1/agents/status")
async def get_agents_status(
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    return {
        "enabled": orchestrator.is_enabled,
        "disabled_reason": orchestrator.disabled_reason,
        "pending_approvals": len(orchestrator.list_pending_approvals()),
        "total_tasks": len(orchestrator.list_tasks()),
    }


@router.post("/api/v1/agents/disable")
async def disable_agents(
    payload: AgentDisableRequest | None = Body(default=None),
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    reason = payload.reason if payload else "Disabled via operator kill switch"
    cancelled_ids = orchestrator.disable(reason=reason)
    return {
        "enabled": orchestrator.is_enabled,
        "disabled_reason": orchestrator.disabled_reason,
        "cancelled_task_ids": cancelled_ids,
    }


@router.post("/api/v1/agents/enable")
async def enable_agents(
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    orchestrator.enable()
    return {
        "enabled": orchestrator.is_enabled,
        "disabled_reason": orchestrator.disabled_reason,
    }


@router.get("/api/v1/agents/tasks")
async def list_agent_tasks(
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    tasks = orchestrator.list_tasks()
    return {
        "tasks": [serialize_task_state(state) for state in reversed(tasks)],
        "count": len(tasks),
    }


@router.get("/api/v1/agents/tasks/{task_id}")
async def get_agent_task(
    task_id: str,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    try:
        state = orchestrator.get_task(task_id)
        records = orchestrator.get_task_history(task_id)
    except TaskNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    response = serialize_task_state(state)
    response["history"] = [
        {
            "record_id": r.record_id,
            "step_id": r.step_id,
            "tool_name": r.tool_name,
            "attempt": r.attempt,
            "status": r.status.value,
            "duration_ms": r.duration_ms,
            "error": r.error,
            "injection_flags": list(r.injection_flags),
        }
        for r in records
    ]
    return response


@router.post("/api/v1/agents/tasks/{task_id}/cancel")
async def cancel_agent_task(
    task_id: str,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    try:
        state = orchestrator.cancel_task(task_id)
    except TaskNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return serialize_task_state(state)


@router.get("/api/v1/agents/approvals")
async def list_pending_approvals(
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    pending = orchestrator.list_pending_approvals()
    return {
        "approvals": [serialize_approval(req) for req in pending],
        "count": len(pending),
    }


@router.post("/api/v1/agents/approvals/{approval_id}/approve")
async def approve_agent_action(
    approval_id: str,
    payload: ApprovalDecisionRequest | None = Body(default=None),
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    try:
        state = await orchestrator.approve_and_resume(
            approval_id,
            note=payload.note if payload else None,
        )
    except AgentDisabledError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except TaskNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return serialize_task_state(state)


@router.post("/api/v1/agents/approvals/{approval_id}/deny")
async def deny_agent_action(
    approval_id: str,
    payload: ApprovalDecisionRequest | None = Body(default=None),
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    try:
        state = orchestrator.deny_approval(
            approval_id,
            reason=payload.note if payload else None,
        )
    except TaskNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return serialize_task_state(state)
