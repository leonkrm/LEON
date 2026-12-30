from typing import Any

from pydantic import BaseModel, ValidationError

from modules.agent.exceptions import (
    ToolArgumentError,
    ToolNotFoundError,
    ToolRegistrationError,
)
from modules.agent.models import AccessMode, ToolSpec
from modules.agent.security import assert_not_forbidden_tool


class ToolRegistry:
    """Central whitelisted registry for all LEON agent tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec, *, overwrite: bool = False) -> None:
        assert_not_forbidden_tool(spec.name)

        name = spec.name.strip()
        if not name:
            raise ToolRegistrationError("Tool name cannot be empty")
        if name in self._tools and not overwrite:
            raise ToolRegistrationError(f"Tool '{name}' is already registered")
        if not issubclass(spec.args_schema, BaseModel):
            raise ToolRegistrationError(
                f"Tool '{name}' args_schema must be a Pydantic BaseModel"
            )

        self._tools[name] = spec

    def has_tool(self, name: str) -> bool:
        return name.strip() in self._tools

    def get(self, name: str) -> ToolSpec:
        cleaned = name.strip()
        assert_not_forbidden_tool(cleaned)
        spec = self._tools.get(cleaned)
        if spec is None:
            raise ToolNotFoundError(f"Unknown tool: '{cleaned}'")
        return spec

    def list_tools(
        self,
        *,
        access_mode: AccessMode | None = None,
    ) -> list[ToolSpec]:
        specs = list(self._tools.values())
        if access_mode is not None:
            specs = [item for item in specs if item.access_mode == access_mode]
        return sorted(specs, key=lambda item: item.name)

    def validate_arguments(
        self,
        tool_name: str,
        raw_arguments: dict[str, Any],
    ) -> BaseModel:
        spec = self.get(tool_name)
        if not isinstance(raw_arguments, dict):
            raise ToolArgumentError(
                f"Arguments for tool '{tool_name}' must be a mapping"
            )
        try:
            return spec.args_schema.model_validate(raw_arguments)
        except ValidationError as error:
            raise ToolArgumentError(
                f"Invalid arguments for tool '{tool_name}': {error}"
            ) from error
