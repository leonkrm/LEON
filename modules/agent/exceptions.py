class AgentError(RuntimeError):
    """Base exception for LEON Agent & Tools System."""


class ToolRegistrationError(AgentError):
    """Raised when registering an invalid or forbidden tool."""


class ToolNotFoundError(AgentError):
    """Raised when a requested tool is not registered."""


class ToolArgumentError(AgentError):
    """Raised when tool arguments fail schema or security validation."""


class ToolExecutionError(AgentError):
    """Raised when a tool fails during execution."""


class TransientToolError(ToolExecutionError):
    """Retryable execution error (e.g. temporary I/O or transient service failure)."""


class ToolTimeoutError(TransientToolError):
    """Raised when a tool exceeds its allowed execution timeout."""


class PermissionRequiredError(AgentError):
    """Raised when an action requires explicit user confirmation before proceeding."""

    def __init__(self, message: str, *, approval_id: str) -> None:
        super().__init__(message)
        self.approval_id = approval_id


class PermissionDeniedError(AgentError):
    """Raised when the user or policy denies execution of a tool action."""


class ForbiddenActionError(PermissionDeniedError):
    """Raised when a prohibited action (shell exec, deletion, git push, pkg install) is attempted."""


class SandboxViolationError(ForbiddenActionError):
    """Raised when a file operation attempts to escape the allowed workspace sandbox."""


class TaskNotFoundError(AgentError):
    """Raised when a task or approval record cannot be found."""


class TaskCancelledError(AgentError):
    """Raised when a task has been cancelled by the user."""


class PlanValidationError(AgentError):
    """Raised when a task plan violates agent allowlists or safety constraints."""


class AgentDisabledError(AgentError):
    """Raised when agent execution has been safely disabled via the emergency kill switch."""
