from pathlib import Path

import pytest

from modules.agent import (
    StepStatus,
    TaskStatus,
    build_default_agent_orchestrator,
)
from modules.knowledge import KnowledgeService, SQLiteVectorStore


@pytest.mark.asyncio
async def test_file_agent_approval_flow_approve_and_deny(tmp_path: Path) -> None:
    ws = tmp_path / "file_ws"
    ws.mkdir()
    (ws / "readme.txt").write_text("Hello LEON v1", encoding="utf-8")

    orchestrator = build_default_agent_orchestrator(ws)

    # Multi-step task: read (auto) -> create (requires approval) -> edit (requires approval)
    paused = await orchestrator.run_task(
        "Inspect readme, create draft, and update readme",
        agent_name="file",
        steps=[
            {"tool_name": "file_read", "arguments": {"path": "readme.txt"}},
            {
                "tool_name": "file_create",
                "arguments": {"path": "drafts/summary.md", "content": "# Summary\nOK"},
            },
            {
                "tool_name": "file_edit",
                "arguments": {
                    "path": "readme.txt",
                    "target": "v1",
                    "replacement": "v2",
                },
            },
        ],
    )

    assert paused.status == TaskStatus.AWAITING_APPROVAL
    assert paused.plan.steps[0].status == StepStatus.COMPLETED
    assert paused.plan.steps[1].status == StepStatus.AWAITING_APPROVAL
    assert paused.pending_approval_id is not None
    assert not (ws / "drafts" / "summary.md").exists()

    # Approve step 2 (file_create) -> creates file, then pauses at step 3 (file_edit).
    paused2 = await orchestrator.approve_and_resume(
        paused.pending_approval_id,
        note="Looks safe",
    )
    assert (ws / "drafts" / "summary.md").exists()
    assert paused2.status == TaskStatus.AWAITING_APPROVAL
    assert paused2.plan.steps[1].status == StepStatus.COMPLETED
    assert paused2.plan.steps[2].status == StepStatus.AWAITING_APPROVAL
    assert paused2.pending_approval_id is not None

    # Deny step 3 (file_edit) -> task DENIED and readme.txt remains untouched!
    denied = orchestrator.deny_approval(
        paused2.pending_approval_id,
        reason="Do not change readme",
    )
    assert denied.status == TaskStatus.DENIED
    assert denied.plan.steps[2].status == StepStatus.DENIED
    assert (ws / "readme.txt").read_text(encoding="utf-8") == "Hello LEON v1"


@pytest.mark.asyncio
async def test_coding_agent_multi_step_analysis_and_test_creation(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "code_ws"
    (ws / "src").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "src" / "good.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (ws / "src" / "broken.py").write_text(
        "def oops(:\n    return 1\n",
        encoding="utf-8",
    )

    orchestrator = build_default_agent_orchestrator(ws)

    # 1. Default CodingAgent read-only plan finds syntax error without executing code.
    state = await orchestrator.run_task(
        "Analyze project code and check for syntax errors",
        agent_name="coding",
    )
    assert state.status == TaskStatus.COMPLETED
    syntax_result = state.plan.steps[1].result
    assert syntax_result is not None
    assert syntax_result.data["error_count"] == 1
    assert syntax_result.data["errors"][0]["file"] == "src/broken.py"

    # 2. Propose fix + create unit test (requires approval before writing to tests/).
    test_task = await orchestrator.run_task(
        "Propose fix and create unit test",
        agent_name="coding",
        steps=[
            {"tool_name": "code_propose_fix", "arguments": {"path": "src/broken.py"}},
            {
                "tool_name": "code_create_test",
                "arguments": {
                    "test_path": "tests/test_add.py",
                    "content": "def test_smoke():\n    assert 1 + 1 == 2\n",
                },
            },
        ],
    )
    assert test_task.status == TaskStatus.AWAITING_APPROVAL
    assert not (ws / "tests" / "test_add.py").exists()

    completed = await orchestrator.approve_and_resume(test_task.pending_approval_id)  # type: ignore[arg-type]
    assert completed.status == TaskStatus.COMPLETED
    assert (ws / "tests" / "test_add.py").exists()


@pytest.mark.asyncio
async def test_research_agent_searches_compares_and_reports(tmp_path: Path) -> None:
    ws = tmp_path / "research_ws"
    ws.mkdir()

    doc1 = tmp_path / "book_a.md"
    doc1.write_text(
        "# Solar Systems\n\nEuropa has a subsurface liquid water ocean beneath its icy crust.",
        encoding="utf-8",
    )
    doc2 = tmp_path / "book_b.txt"
    doc2.write_text(
        "Astrobiology notes: Europa tidal heating keeps its subsurface ocean liquid.",
        encoding="utf-8",
    )

    store = SQLiteVectorStore(tmp_path / "kb.db")
    kb = KnowledgeService(vector_store=store)
    kb.initialize()
    try:
        kb.ingest_file(doc1)
        kb.ingest_file(doc2)

        orchestrator = build_default_agent_orchestrator(
            ws,
            knowledge_service=kb,
        )
        state = await orchestrator.run_task(
            "Europa subsurface liquid ocean",
            agent_name="research",
        )
        assert state.status == TaskStatus.COMPLETED
        assert len(state.plan.steps) == 3

        compare_data = state.plan.steps[1].result.data  # type: ignore[union-attr]
        assert compare_data["source_count"] == 2

        report_data = state.plan.steps[2].result.data  # type: ignore[union-attr]
        assert report_data["grounded"] is True
        assert "Research Report" in report_data["report"]
        assert len(report_data["sources"]) >= 2

        # Cross-agent privilege check: ResearchAgent CANNOT invoke file_create!
        forbidden_cross = await orchestrator.run_task(
            "Attempt unauthorized write via research agent",
            agent_name="research",
            steps=[
                {
                    "tool_name": "file_create",
                    "arguments": {"path": "unauthorized.txt", "content": "x"},
                }
            ],
        )
        assert forbidden_cross.status == TaskStatus.DENIED
    finally:
        kb.close()


@pytest.mark.asyncio
async def test_system_agent_diagnostics_and_service_status(tmp_path: Path) -> None:
    ws = tmp_path / "sys_ws"
    ws.mkdir()

    class HealthyStubRouter:
        async def health(self) -> bool:
            return True

    orchestrator = build_default_agent_orchestrator(
        ws,
        model_router=HealthyStubRouter(),
    )
    state = await orchestrator.run_task(
        "Check system health and diagnostics",
        agent_name="system",
    )
    assert state.status == TaskStatus.COMPLETED
    assert len(state.plan.steps) == 3

    sys_info = state.plan.steps[0].result.data  # type: ignore[union-attr]
    assert sys_info["os"] == "Linux"
    assert sys_info["python_version"].startswith("3.13")

    svc_status = state.plan.steps[1].result.data  # type: ignore[union-attr]
    assert svc_status["model_router"] == "connected"

    diag = state.plan.steps[2].result.data  # type: ignore[union-attr]
    assert diag["command"] == "python_version"
    assert diag["exit_code"] == 0
    assert "Python 3.13" in diag["stdout"]
