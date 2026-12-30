from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_memory_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure no test ever reads or modifies a user's persistent databases."""
    monkeypatch.setenv(
        "LEON_MEMORY_DB_PATH",
        str(tmp_path / "leon_test_memory.db"),
    )
    monkeypatch.setenv(
        "LEON_KNOWLEDGE_DB_PATH",
        str(tmp_path / "leon_test_knowledge.db"),
    )
    agent_ws = tmp_path / "agent_workspace"
    agent_ws.mkdir(exist_ok=True)
    monkeypatch.setenv("LEON_AGENT_WORKSPACE", str(agent_ws))
    monkeypatch.setenv("LEON_BACKUP_DIR", str(tmp_path / "backups"))
