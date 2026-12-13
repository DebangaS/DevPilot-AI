"""In-memory state models for autonomous task runs."""

from dataclasses import dataclass, field
from enum import StrEnum

from app.tools.outcomes import ToolOutcomeKind


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    UNVERIFIED = "unverified"
    PARTIAL = "partial"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class ExpectedOutput:
    path: str
    criteria: list[str]
    exact_content: str | None = None


@dataclass
class TaskState:
    task_id: str
    description: str
    dependencies: list[str] = field(default_factory=list)
    expected_outputs: list[ExpectedOutput] = field(default_factory=list)
    acceptance_outputs: list[ExpectedOutput] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    structural_status: TaskStatus | None = None
    acceptance_status: TaskStatus = TaskStatus.UNVERIFIED
    attempts: int = 0
    output: str = ""
    verification_evidence: str = ""
    errors: list[str] = field(default_factory=list)


@dataclass
class ExecutionReport:
    """Autonomous execution state with explicit verification scope."""

    objective: str
    tasks: list[TaskState]
    status: TaskStatus
    errors: list[str] = field(default_factory=list)
    verification_scope: str = "structural_checks_only_unverified"


@dataclass
class ToolObservation:
    name: str
    result: object
    outcome: ToolOutcomeKind
    normalized_path: str | None = None

    @property
    def succeeded(self) -> bool:
        """Compatibility view for callers that only need a boolean result."""
        return self.outcome is ToolOutcomeKind.SUCCEEDED

    @property
    def security_denied(self) -> bool:
        return self.outcome is ToolOutcomeKind.SECURITY_DENIED


@dataclass
class AgentRunResult:
    output: str
    tool_observations: list[ToolObservation] = field(default_factory=list)


@dataclass
class VerificationResult:
    status: TaskStatus
    evidence: str
    security_violation: bool = False
    structural_status: TaskStatus | None = None
    acceptance_status: TaskStatus = TaskStatus.UNVERIFIED
