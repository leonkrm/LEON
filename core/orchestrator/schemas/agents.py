from pydantic import BaseModel, Field, field_validator


class AgentStepInput(BaseModel):
    step_id: str | None = None
    description: str | None = None
    tool_name: str = Field(min_length=1, max_length=128)
    arguments: dict[str, object] = Field(default_factory=dict)
    max_retries: int | None = Field(default=None, ge=0, le=5)
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=60.0)
    fallback_tool: str | None = None
    fallback_arguments: dict[str, object] | None = None


class AgentTaskCreateRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=4000)
    agent_name: str | None = Field(default=None, min_length=1, max_length=64)
    steps: list[AgentStepInput] | None = None

    @field_validator("goal")
    @classmethod
    def validate_goal(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Goal cannot be empty or whitespace")
        return value


class ApprovalDecisionRequest(BaseModel):
    note: str | None = Field(default=None, max_length=500)


class AgentDisableRequest(BaseModel):
    reason: str = Field(
        default="Disabled via operator kill switch",
        min_length=1,
        max_length=256,
    )
