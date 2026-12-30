from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from modules.agent.exceptions import ToolExecutionError
from modules.agent.models import AccessMode, ToolSpec
from modules.agent.registry import ToolRegistry
from modules.agent.security import WorkspaceGuard


_SKIP_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", ".pytest_cache", "secrets", ".ssh"})


class FileSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: str = Field(default=".", min_length=1, max_length=512)
    pattern: str = Field(default="*", min_length=1, max_length=128)
    max_results: int = Field(default=50, ge=1, le=200)


class FileReadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=512)
    max_chars: int = Field(default=8000, ge=50, le=50000)


class FileCreateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=512)
    content: str = Field(max_length=100000)


class FileEditArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=512)
    target: str = Field(min_length=1, max_length=20000)
    replacement: str = Field(max_length=20000)


def register_file_tools(
    registry: ToolRegistry,
    workspace: WorkspaceGuard,
) -> list[str]:
    def _file_search(args: FileSearchArgs) -> dict[str, object]:
        base_dir = workspace.resolve_directory(args.directory)
        if not base_dir.exists() or not base_dir.is_dir():
            raise ToolExecutionError(f"Directory not found: '{args.directory}'")

        matches: list[str] = []
        for path in sorted(base_dir.rglob(args.pattern)):
            if not path.is_file():
                continue
            try:
                resolved = workspace.resolve_read_path(path)
            except Exception:
                continue
            rel = resolved.relative_to(workspace.root)
            if set(rel.parts) & _SKIP_DIRS:
                continue
            matches.append(rel.as_posix())
            if len(matches) >= args.max_results:
                break

        return {
            "directory": args.directory,
            "pattern": args.pattern,
            "files": matches,
            "count": len(matches),
        }

    def _file_read(args: FileReadArgs) -> dict[str, object]:
        target = workspace.resolve_read_path(args.path)
        if not target.exists() or not target.is_file():
            raise ToolExecutionError(f"File not found: '{args.path}'")

        raw = target.read_bytes()
        if b"\x00" in raw:
            raise ToolExecutionError(
                f"File '{args.path}' appears to be binary and cannot be read as text"
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ToolExecutionError(
                f"File '{args.path}' is not valid UTF-8 text"
            ) from error

        truncated = len(text) > args.max_chars
        content = text[: args.max_chars]
        return {
            "path": target.relative_to(workspace.root).as_posix(),
            "content": content,
            "truncated": truncated,
            "size_bytes": len(raw),
        }

    def _file_create(args: FileCreateArgs) -> dict[str, object]:
        target = workspace.resolve_write_path(args.path)
        if target.exists():
            raise ToolExecutionError(
                f"File already exists: '{args.path}'. Use file_edit to modify it."
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args.content, encoding="utf-8")
        return {
            "path": target.relative_to(workspace.root).as_posix(),
            "status": "created",
            "bytes_written": len(args.content.encode("utf-8")),
        }

    def _file_edit(args: FileEditArgs) -> dict[str, object]:
        target = workspace.resolve_write_path(args.path)
        if not target.exists() or not target.is_file():
            raise ToolExecutionError(f"File not found: '{args.path}'")

        existing = target.read_text(encoding="utf-8")
        occurrences = existing.count(args.target)
        if occurrences == 0:
            raise ToolExecutionError(
                f"Target snippet not found in '{args.path}'"
            )

        updated = existing.replace(args.target, args.replacement, 1)
        target.write_text(updated, encoding="utf-8")
        return {
            "path": target.relative_to(workspace.root).as_posix(),
            "status": "edited",
            "replacements": 1,
        }

    specs = [
        ToolSpec(
            name="file_search",
            description="Search for files inside the allowed workspace directory.",
            access_mode=AccessMode.READ_ONLY,
            args_schema=FileSearchArgs,
            handler=_file_search,
            timeout_seconds=10.0,
            requires_confirmation=False,
        ),
        ToolSpec(
            name="file_read",
            description="Read UTF-8 text content from a file inside the workspace.",
            access_mode=AccessMode.READ_ONLY,
            args_schema=FileReadArgs,
            handler=_file_read,
            timeout_seconds=10.0,
            requires_confirmation=False,
        ),
        ToolSpec(
            name="file_create",
            description="Create a new UTF-8 file inside the workspace (requires user approval).",
            access_mode=AccessMode.WRITE,
            args_schema=FileCreateArgs,
            handler=_file_create,
            timeout_seconds=10.0,
            requires_confirmation=True,
            pre_check=lambda args: workspace.resolve_write_path(args.path),  # type: ignore[attr-defined]
        ),
        ToolSpec(
            name="file_edit",
            description="Replace a target snippet inside an existing workspace file (requires user approval).",
            access_mode=AccessMode.WRITE,
            args_schema=FileEditArgs,
            handler=_file_edit,
            timeout_seconds=10.0,
            requires_confirmation=True,
            pre_check=lambda args: workspace.resolve_write_path(args.path),  # type: ignore[attr-defined]
        ),
    ]
    for spec in specs:
        registry.register(spec)
    return [spec.name for spec in specs]
