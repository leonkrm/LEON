import asyncio
import os
from pathlib import Path
import platform
import shutil
import sys
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from modules.agent.exceptions import ForbiddenActionError, ToolExecutionError
from modules.agent.models import AccessMode, ToolSpec
from modules.agent.registry import ToolRegistry
from modules.agent.security import WorkspaceGuard


# Strictly pre-approved read-only diagnostic commands (NO shell=True, NO user args).
ALLOWED_DIAGNOSTIC_COMMANDS: dict[str, tuple[str, ...]] = {
    "python_version": (sys.executable, "--version"),
    "uname": ("uname", "-srm"),
    "uptime": ("uptime", "-p"),
    "disk_usage": ("df", "-h", "."),
    "git_status": ("git", "status", "-sb"),
}


class SystemInfoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServiceStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DiagnosticCommandArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: str = Field(min_length=1, max_length=64)


def _read_meminfo_mb() -> dict[str, int]:
    result: dict[str, int] = {}
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return result
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:")):
                key, value = line.split(":", 1)
                kb = int(value.strip().split()[0])
                result[key.lower() + "_mb"] = kb // 1024
    except (OSError, ValueError):
        return result
    return result


def register_system_tools(
    registry: ToolRegistry,
    workspace: WorkspaceGuard,
    *,
    model_router: Any | None = None,
    memory_service: Any | None = None,
    knowledge_service: Any | None = None,
) -> list[str]:
    def _system_info(_: SystemInfoArgs) -> dict[str, object]:
        disk = shutil.disk_usage(workspace.root)
        return {
            "os": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "memory": _read_meminfo_mb(),
            "workspace_disk_free_gb": round(disk.free / (1024**3), 2),
        }

    async def _service_status(_: ServiceStatusArgs) -> dict[str, object]:
        status: dict[str, object] = {}
        if model_router is not None:
            try:
                status["model_router"] = (
                    "connected" if await model_router.health() else "unavailable"
                )
            except Exception:
                status["model_router"] = "unavailable"
        else:
            status["model_router"] = "not_configured"

        if memory_service is not None:
            status["memory"] = (
                "connected" if memory_service.health_check() else "unavailable"
            )
        else:
            status["memory"] = "not_configured"

        if knowledge_service is not None:
            status["knowledge"] = (
                "connected" if knowledge_service.health_check() else "unavailable"
            )
        else:
            status["knowledge"] = "not_configured"

        return status

    async def _run_diagnostic(args: DiagnosticCommandArgs) -> dict[str, object]:
        key = args.command.strip().lower()
        argv = ALLOWED_DIAGNOSTIC_COMMANDS.get(key)
        if argv is None:
            allowed = ", ".join(sorted(ALLOWED_DIAGNOSTIC_COMMANDS))
            raise ForbiddenActionError(
                f"Diagnostic command '{args.command}' is not allowlisted. "
                f"Allowed read-only commands: {allowed}"
            )

        if shutil.which(argv[0]) is None and not Path(argv[0]).exists():
            raise ToolExecutionError(f"Diagnostic binary not available: {argv[0]}")

        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(workspace.root),
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, stderr_bytes = await process.communicate()
        stdout = stdout_bytes[:4096].decode("utf-8", errors="replace").strip()
        stderr = stderr_bytes[:2048].decode("utf-8", errors="replace").strip()

        return {
            "command": key,
            "exit_code": process.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }

    specs = [
        ToolSpec(
            name="system_info",
            description="Read host OS, Python, CPU, RAM, and workspace disk diagnostics.",
            access_mode=AccessMode.SYSTEM_DIAGNOSTIC,
            args_schema=SystemInfoArgs,
            handler=_system_info,
            timeout_seconds=5.0,
        ),
        ToolSpec(
            name="system_service_status",
            description="Check health of internal LEON services (model router, memory, knowledge).",
            access_mode=AccessMode.SYSTEM_DIAGNOSTIC,
            args_schema=ServiceStatusArgs,
            handler=_service_status,
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="system_run_diagnostic",
            description=(
                "Run a strictly allowlisted read-only diagnostic command "
                "(python_version, uname, uptime, disk_usage, git_status)."
            ),
            access_mode=AccessMode.SYSTEM_DIAGNOSTIC,
            args_schema=DiagnosticCommandArgs,
            handler=_run_diagnostic,
            timeout_seconds=5.0,
        ),
    ]
    for spec in specs:
        registry.register(spec)
    return [spec.name for spec in specs]
