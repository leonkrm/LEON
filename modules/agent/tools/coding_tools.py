import ast
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from modules.agent.exceptions import SandboxViolationError, ToolExecutionError
from modules.agent.models import AccessMode, ToolSpec
from modules.agent.registry import ToolRegistry
from modules.agent.security import WorkspaceGuard


_SKIP_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", ".pytest_cache", "secrets", ".ssh"})


class ProjectStructureArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: str = Field(default=".", min_length=1, max_length=512)
    max_depth: int = Field(default=3, ge=1, le=6)


class CodeSyntaxCheckArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(default=".", min_length=1, max_length=512)


class CodeSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=256)
    directory: str = Field(default=".", min_length=1, max_length=512)
    max_matches: int = Field(default=30, ge=1, le=100)


class CodeProposeFixArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=512)
    issue_description: str = Field(default="", max_length=1000)


class CodeCreateTestArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_path: str = Field(min_length=1, max_length=512)
    content: str = Field(min_length=1, max_length=50000)


def register_coding_tools(
    registry: ToolRegistry,
    workspace: WorkspaceGuard,
) -> list[str]:
    def _project_structure(args: ProjectStructureArgs) -> dict[str, object]:
        root = workspace.resolve_directory(args.directory)
        if not root.exists() or not root.is_dir():
            raise ToolExecutionError(f"Directory not found: '{args.directory}'")

        entries: list[str] = []
        python_files = 0
        for path in sorted(root.rglob("*")):
            rel = path.relative_to(root)
            if len(rel.parts) > args.max_depth:
                continue
            if set(rel.parts) & _SKIP_DIRS:
                continue
            if path.is_file():
                try:
                    workspace.resolve_read_path(path)
                except Exception:
                    continue
                if path.suffix == ".py":
                    python_files += 1
                entries.append(rel.as_posix())
            elif path.is_dir():
                entries.append(rel.as_posix() + "/")
            if len(entries) >= 200:
                break

        return {
            "directory": args.directory,
            "python_files": python_files,
            "entries": entries,
        }

    def _syntax_check(args: CodeSyntaxCheckArgs) -> dict[str, object]:
        candidate = workspace.resolve_directory(args.path)
        if not candidate.exists():
            raise ToolExecutionError(f"Path not found: '{args.path}'")

        files: list[Path]
        if candidate.is_file():
            files = [workspace.resolve_read_path(candidate)]
        else:
            files = [
                p
                for p in sorted(candidate.rglob("*.py"))
                if not (set(p.relative_to(workspace.root).parts) & _SKIP_DIRS)
            ]

        errors: list[dict[str, object]] = []
        checked = 0
        for py_file in files:
            try:
                resolved = workspace.resolve_read_path(py_file)
                source = resolved.read_text(encoding="utf-8")
            except Exception:
                continue
            checked += 1
            try:
                ast.parse(source, filename=str(resolved))
            except SyntaxError as exc:
                errors.append(
                    {
                        "file": resolved.relative_to(workspace.root).as_posix(),
                        "line": exc.lineno,
                        "offset": exc.offset,
                        "message": exc.msg,
                    }
                )

        return {
            "checked_files": checked,
            "error_count": len(errors),
            "errors": errors,
        }

    def _code_search(args: CodeSearchArgs) -> dict[str, object]:
        base = workspace.resolve_directory(args.directory)
        if not base.exists() or not base.is_dir():
            raise ToolExecutionError(f"Directory not found: '{args.directory}'")

        needle = args.query.casefold()
        matches: list[dict[str, object]] = []

        for py_file in sorted(base.rglob("*.py")):
            rel = py_file.relative_to(workspace.root)
            if set(rel.parts) & _SKIP_DIRS:
                continue
            try:
                resolved = workspace.resolve_read_path(py_file)
                lines = resolved.read_text(encoding="utf-8").splitlines()
            except Exception:
                continue

            for lineno, line in enumerate(lines, start=1):
                if needle in line.casefold():
                    matches.append(
                        {
                            "file": rel.as_posix(),
                            "line": lineno,
                            "text": line.strip()[:200],
                        }
                    )
                    if len(matches) >= args.max_matches:
                        return {"query": args.query, "matches": matches}

        return {"query": args.query, "matches": matches}

    def _propose_fix(args: CodeProposeFixArgs) -> dict[str, object]:
        resolved = workspace.resolve_read_path(args.path)
        if not resolved.exists() or not resolved.is_file():
            raise ToolExecutionError(f"Source file not found: '{args.path}'")

        source = resolved.read_text(encoding="utf-8")
        rel_path = resolved.relative_to(workspace.root).as_posix()
        proposals: list[str] = []

        try:
            tree = ast.parse(source, filename=str(resolved))
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler) and node.type is None:
                    proposals.append(
                        f"Line {node.lineno}: Replace bare 'except:' with explicit exception type."
                    )
        except SyntaxError as exc:
            proposals.append(
                f"Line {exc.lineno}: Fix syntax error ({exc.msg})."
            )

        if not proposals:
            note = args.issue_description or "No syntax errors detected."
            proposals.append(
                f"Review '{rel_path}' logic against issue: {note} "
                "(apply edits via confirmation-gated file_edit)."
            )

        return {
            "file": rel_path,
            "proposals": proposals,
            "requires_approval_to_apply": True,
        }

    def _create_test(args: CodeCreateTestArgs) -> dict[str, object]:
        resolved = workspace.resolve_write_path(args.test_path)
        rel = resolved.relative_to(workspace.root)
        if not rel.parts or rel.parts[0] != "tests":
            raise SandboxViolationError(
                "code_create_test may only create files inside the 'tests/' directory"
            )
        if not resolved.name.startswith("test_") or resolved.suffix != ".py":
            raise SandboxViolationError(
                "Test filename must match 'test_*.py'"
            )
        if resolved.exists():
            raise ToolExecutionError(
                f"Test file already exists: '{rel.as_posix()}'"
            )

        # Verify generated test code parses cleanly before writing.
        try:
            ast.parse(args.content, filename=resolved.name)
        except SyntaxError as exc:
            raise ToolExecutionError(
                f"Generated test has invalid Python syntax at line {exc.lineno}: {exc.msg}"
            ) from exc

        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(args.content, encoding="utf-8")
        return {
            "path": rel.as_posix(),
            "status": "created",
        }

    def _pre_check_test_path(args: CodeCreateTestArgs) -> None:
        resolved = workspace.resolve_write_path(args.test_path)
        rel = resolved.relative_to(workspace.root)
        if not rel.parts or rel.parts[0] != "tests":
            raise SandboxViolationError(
                "code_create_test may only create files inside the 'tests/' directory"
            )
        if not resolved.name.startswith("test_") or resolved.suffix != ".py":
            raise SandboxViolationError(
                "Test filename must match 'test_*.py'"
            )

    specs = [
        ToolSpec(
            name="code_project_structure",
            description="Inspect project directory structure and Python files inside workspace.",
            access_mode=AccessMode.READ_ONLY,
            args_schema=ProjectStructureArgs,
            handler=_project_structure,
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="code_syntax_check",
            description="Static AST syntax analysis of Python files without executing code.",
            access_mode=AccessMode.READ_ONLY,
            args_schema=CodeSyntaxCheckArgs,
            handler=_syntax_check,
            timeout_seconds=15.0,
        ),
        ToolSpec(
            name="code_search",
            description="Search for symbols or text patterns in Python source files.",
            access_mode=AccessMode.READ_ONLY,
            args_schema=CodeSearchArgs,
            handler=_code_search,
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="code_propose_fix",
            description="Inspect a Python file and propose non-destructive fixes.",
            access_mode=AccessMode.READ_ONLY,
            args_schema=CodeProposeFixArgs,
            handler=_propose_fix,
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="code_create_test",
            description="Create a new pytest file under tests/ (requires user approval).",
            access_mode=AccessMode.WRITE,
            args_schema=CodeCreateTestArgs,
            handler=_create_test,
            timeout_seconds=10.0,
            requires_confirmation=True,
            pre_check=_pre_check_test_path,  # type: ignore[arg-type]
        ),
    ]
    for spec in specs:
        registry.register(spec)
    return [spec.name for spec in specs]
