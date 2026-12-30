from dataclasses import dataclass
from typing import Any

from modules.agent.exceptions import PlanValidationError
from modules.agent.models import PlanStep, TaskPlan
from modules.agent.security import assert_not_forbidden_goal


@dataclass(frozen=True)
class AgentProfile:
    name: str
    description: str
    allowed_tools: frozenset[str]


RESEARCH_AGENT = AgentProfile(
    name="research",
    description=(
        "Searches LEON's local knowledge base, analyzes documents, compares "
        "sources, and compiles grounded reports (read-only)."
    ),
    allowed_tools=frozenset(
        {
            "knowledge_list_documents",
            "knowledge_search",
            "knowledge_compare_sources",
            "research_generate_report",
            "file_read",
        }
    ),
)

CODING_AGENT = AgentProfile(
    name="coding",
    description=(
        "Inspects project structure, reads code, detects syntax errors, "
        "proposes fixes, and creates tests with user approval."
    ),
    allowed_tools=frozenset(
        {
            "code_project_structure",
            "code_syntax_check",
            "code_search",
            "code_propose_fix",
            "code_create_test",
            "file_read",
            "file_search",
            "file_edit",
        }
    ),
)

FILE_AGENT = AgentProfile(
    name="file",
    description=(
        "Searches and reads workspace documents, and creates or edits files "
        "inside the sandbox with explicit user confirmation."
    ),
    allowed_tools=frozenset(
        {
            "file_search",
            "file_read",
            "file_create",
            "file_edit",
        }
    ),
)

SYSTEM_AGENT = AgentProfile(
    name="system",
    description=(
        "Reads host diagnostics, checks LEON service health, and runs "
        "strictly allowlisted read-only diagnostic commands."
    ),
    allowed_tools=frozenset(
        {
            "system_info",
            "system_service_status",
            "system_run_diagnostic",
        }
    ),
)

DEFAULT_AGENTS: dict[str, AgentProfile] = {
    agent.name: agent
    for agent in (RESEARCH_AGENT, CODING_AGENT, FILE_AGENT, SYSTEM_AGENT)
}


class TaskPlanner:
    """Plans safe, validated multi-step tool executions for LEON agents."""

    def __init__(self, agents: dict[str, AgentProfile] | None = None) -> None:
        self.agents = dict(agents) if agents is not None else dict(DEFAULT_AGENTS)

    def get_agent(self, agent_name: str) -> AgentProfile:
        cleaned = agent_name.strip().lower()
        agent = self.agents.get(cleaned)
        if agent is None:
            available = ", ".join(sorted(self.agents))
            raise PlanValidationError(
                f"Unknown agent '{agent_name}'. Available agents: {available}"
            )
        return agent

    def select_agent_for_goal(self, goal: str) -> AgentProfile:
        lowered = goal.casefold()
        if any(
            kw in lowered
            for kw in (
                "research",
                "knowledge",
                "compare",
                "report",
                "исследован",
                "сравни",
                "отчёт",
                "отчет",
                "источник",
                "книг",
            )
        ):
            return self.agents["research"]

        if any(
            kw in lowered
            for kw in (
                "code",
                "syntax",
                "bug",
                "error",
                "test",
                "проект",
                "код",
                "ошибк",
                "тест",
            )
        ):
            return self.agents["coding"]

        if any(
            kw in lowered
            for kw in (
                "system",
                "health",
                "service",
                "diagnostic",
                "cpu",
                "ram",
                "disk",
                "систем",
                "сервис",
                "диагностик",
            )
        ):
            return self.agents["system"]

        return self.agents["file"]

    def build_plan(
        self,
        goal: str,
        *,
        agent_name: str | None = None,
        explicit_steps: list[dict[str, Any]] | None = None,
    ) -> TaskPlan:
        cleaned_goal = goal.strip()
        if not cleaned_goal:
            raise PlanValidationError("Task goal cannot be empty")

        # Block forbidden goals (file deletion, package install, git push, shell) upfront.
        assert_not_forbidden_goal(cleaned_goal)

        agent = (
            self.get_agent(agent_name)
            if agent_name is not None
            else self.select_agent_for_goal(cleaned_goal)
        )

        if explicit_steps is not None:
            if not explicit_steps:
                raise PlanValidationError("explicit_steps cannot be empty")
            steps: list[PlanStep] = []
            for idx, raw in enumerate(explicit_steps, start=1):
                tool_name = str(raw.get("tool_name", "")).strip()
                if not tool_name:
                    raise PlanValidationError(f"Step {idx} is missing tool_name")
                steps.append(
                    PlanStep(
                        step_id=str(raw.get("step_id") or f"step-{idx}"),
                        description=str(
                            raw.get("description") or f"Run {tool_name}"
                        ),
                        tool_name=tool_name,
                        arguments=dict(raw.get("arguments") or {}),
                        agent_name=agent.name,
                        max_retries=raw.get("max_retries"),
                        timeout_seconds=raw.get("timeout_seconds"),
                        fallback_tool=raw.get("fallback_tool"),
                        fallback_arguments=(
                            dict(raw["fallback_arguments"])
                            if raw.get("fallback_arguments") is not None
                            else None
                        ),
                    )
                )
            return TaskPlan(goal=cleaned_goal, agent_name=agent.name, steps=steps)

        # Deterministic safe multi-step default plans per specialized agent.
        if agent.name == "research":
            steps = [
                PlanStep(
                    step_id="step-1",
                    description="List indexed knowledge base documents",
                    tool_name="knowledge_list_documents",
                    arguments={},
                    agent_name=agent.name,
                ),
                PlanStep(
                    step_id="step-2",
                    description="Compare relevant sources across documents",
                    tool_name="knowledge_compare_sources",
                    arguments={"topic": cleaned_goal},
                    agent_name=agent.name,
                ),
                PlanStep(
                    step_id="step-3",
                    description="Compile grounded Markdown research report",
                    tool_name="research_generate_report",
                    arguments={"topic": cleaned_goal},
                    agent_name=agent.name,
                ),
            ]
        elif agent.name == "coding":
            steps = [
                PlanStep(
                    step_id="step-1",
                    description="Analyze workspace project structure",
                    tool_name="code_project_structure",
                    arguments={"directory": ".", "max_depth": 3},
                    agent_name=agent.name,
                ),
                PlanStep(
                    step_id="step-2",
                    description="Run static AST syntax check on Python sources",
                    tool_name="code_syntax_check",
                    arguments={"path": "."},
                    agent_name=agent.name,
                ),
            ]
        elif agent.name == "system":
            steps = [
                PlanStep(
                    step_id="step-1",
                    description="Collect host OS, CPU, RAM, and disk info",
                    tool_name="system_info",
                    arguments={},
                    agent_name=agent.name,
                ),
                PlanStep(
                    step_id="step-2",
                    description="Check internal LEON service statuses",
                    tool_name="system_service_status",
                    arguments={},
                    agent_name=agent.name,
                ),
                PlanStep(
                    step_id="step-3",
                    description="Run allowlisted python_version diagnostic",
                    tool_name="system_run_diagnostic",
                    arguments={"command": "python_version"},
                    agent_name=agent.name,
                ),
            ]
        else:  # file agent default safe inspection
            steps = [
                PlanStep(
                    step_id="step-1",
                    description="Search workspace files",
                    tool_name="file_search",
                    arguments={"directory": ".", "pattern": "*"},
                    agent_name=agent.name,
                ),
            ]

        return TaskPlan(goal=cleaned_goal, agent_name=agent.name, steps=steps)
