from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from core.orchestrator.main import app


def test_agent_api_end_to_end_approval_cancel_and_forbidden_blocking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "api_agent_ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("initial content", encoding="utf-8")

    monkeypatch.setenv("LEON_AGENT_WORKSPACE", str(ws))
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "mem.db"))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "kb.db"))

    with TestClient(app) as client:
        # 1. List available agents and whitelisted tools
        agents_resp = client.get("/api/v1/agents")
        assert agents_resp.status_code == 200
        agent_names = {a["name"] for a in agents_resp.json()["agents"]}
        assert agent_names == {"research", "coding", "file", "system"}

        # 2. Forbidden goal returns HTTP 403 immediately
        forbidden_resp = client.post(
            "/api/v1/agents/tasks",
            json={"goal": "Run git push origin main now"},
        )
        assert forbidden_resp.status_code == 403

        # 3. Safe multi-step read-only task completes immediately
        read_task = client.post(
            "/api/v1/agents/tasks",
            json={
                "goal": "Find and read hello.txt",
                "agent_name": "file",
                "steps": [
                    {"tool_name": "file_search", "arguments": {"pattern": "*.txt"}},
                    {"tool_name": "file_read", "arguments": {"path": "hello.txt"}},
                ],
            },
        )
        assert read_task.status_code == 201
        read_body = read_task.json()
        assert read_body["status"] == "completed"
        assert "initial content" in read_body["final_output"]

        # Fetch task with execution history
        detail_resp = client.get(f"/api/v1/agents/tasks/{read_body['task_id']}")
        assert detail_resp.status_code == 200
        assert len(detail_resp.json()["history"]) == 2

        # 4. Write task pauses for explicit approval, then completes upon approval
        write_task = client.post(
            "/api/v1/agents/tasks",
            json={
                "goal": "Create report.txt",
                "agent_name": "file",
                "steps": [
                    {
                        "tool_name": "file_create",
                        "arguments": {
                            "path": "output/report.txt",
                            "content": "Safe generated report",
                        },
                    }
                ],
            },
        )
        assert write_task.status_code == 201
        write_body = write_task.json()
        assert write_body["status"] == "awaiting_approval"
        approval_id = write_body["pending_approval_id"]
        assert approval_id is not None
        assert not (ws / "output" / "report.txt").exists()

        pending = client.get("/api/v1/agents/approvals")
        assert pending.status_code == 200
        assert pending.json()["count"] == 1

        approved = client.post(
            f"/api/v1/agents/approvals/{approval_id}/approve",
            json={"note": "Approved in test"},
        )
        assert approved.status_code == 200
        assert approved.json()["status"] == "completed"
        assert (ws / "output" / "report.txt").read_text(encoding="utf-8") == "Safe generated report"

        # 5. Another write task can be cancelled cleanly while awaiting approval
        cancel_task = client.post(
            "/api/v1/agents/tasks",
            json={
                "goal": "Create temp.txt",
                "agent_name": "file",
                "steps": [
                    {
                        "tool_name": "file_create",
                        "arguments": {"path": "temp.txt", "content": "never"},
                    }
                ],
            },
        )
        assert cancel_task.json()["status"] == "awaiting_approval"
        tid = cancel_task.json()["task_id"]

        cancelled = client.post(f"/api/v1/agents/tasks/{tid}/cancel")
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"
        assert not (ws / "temp.txt").exists()
