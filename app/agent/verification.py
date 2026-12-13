"""Separate structural artifact inspection from trusted acceptance checks."""

from collections.abc import Mapping
from collections.abc import Set as AbstractSet

from app.agent.models import ExpectedOutput, TaskState, TaskStatus, VerificationResult
from app.tools.filesystem import (
    WorkspaceFileNotFoundError,
    WorkspaceSecurityError,
    normalize_workspace_relative_path,
    read_file,
    snapshot_file,
)
from app.tools.sensitive import is_sensitive_path

MAX_EXPECTED_OUTPUTS = 10
MAX_CRITERIA_PER_OUTPUT = 10
MAX_CRITERION_LENGTH = 2_000


def capture_artifact_state(task: TaskState) -> dict[str, str | None]:
    """Record pre-execution digests without retaining or returning file contents."""
    state: dict[str, str | None] = {}
    outputs = task.acceptance_outputs or task.expected_outputs
    for expected in outputs:
        if is_sensitive_path(expected.path):
            raise WorkspaceSecurityError(
                "Credential-bearing files are not eligible for autonomous verification."
            )
        state[expected.path] = snapshot_file(expected.path)
    return state


def verify_task(
    objective: str,
    task: TaskState,
    output: str,
    *,
    authorized_overwrites: frozenset[str] = frozenset(),
    successful_write_paths: AbstractSet[str] = frozenset(),
    before_state: Mapping[str, str | None] | None = None,
    require_write: bool = True,
    acceptance_outputs: list[ExpectedOutput] | None = None,
) -> VerificationResult:
    """Inspect artifacts; only independent acceptance outputs can verify success."""
    del objective, output, authorized_overwrites
    contract_outputs = acceptance_outputs
    if contract_outputs is None and task.acceptance_outputs:
        contract_outputs = task.acceptance_outputs
    has_contract = contract_outputs is not None
    expected_outputs = contract_outputs if has_contract else task.expected_outputs

    def result(
        structural_status: TaskStatus,
        evidence: str,
        *,
        security_violation: bool = False,
    ) -> VerificationResult:
        if structural_status is TaskStatus.FAILED:
            status = TaskStatus.FAILED
        elif structural_status is TaskStatus.PARTIAL:
            status = TaskStatus.PARTIAL
        elif structural_status is TaskStatus.SUCCEEDED:
            status = TaskStatus.SUCCEEDED if has_contract else TaskStatus.UNVERIFIED
        else:
            status = TaskStatus.UNVERIFIED
        acceptance_status = (
            TaskStatus.SUCCEEDED
            if has_contract and structural_status is TaskStatus.SUCCEEDED
            else TaskStatus.FAILED
            if has_contract and structural_status is TaskStatus.FAILED
            else TaskStatus.UNVERIFIED
        )
        return VerificationResult(
            status,
            evidence,
            security_violation,
            structural_status,
            acceptance_status,
        )

    if not expected_outputs:
        if has_contract:
            return result(TaskStatus.FAILED, "Acceptance contract has no artifacts.")
        return result(
            TaskStatus.UNVERIFIED,
            "No independent acceptance contract or planner-declared artifacts are available.",
        )
    if len(expected_outputs) > MAX_EXPECTED_OUTPUTS:
        return result(TaskStatus.FAILED, "Task declares too many artifacts.")

    evidence: list[str] = []
    for expected in expected_outputs:
        try:
            normalized_path = normalize_workspace_relative_path(expected.path)
        except (TypeError, ValueError):
            return result(
                TaskStatus.FAILED,
                "An expected artifact path failed workspace security validation.",
                security_violation=True,
            )
        if normalized_path != expected.path:
            return result(
                TaskStatus.FAILED,
                "An expected artifact path was not in normalized workspace-relative form.",
                security_violation=True,
            )
        if is_sensitive_path(normalized_path):
            return result(
                TaskStatus.FAILED,
                "Credential-bearing files are not eligible for autonomous verification.",
                security_violation=True,
            )
        if (
            not isinstance(expected.criteria, list)
            or len(expected.criteria) > MAX_CRITERIA_PER_OUTPUT
            or (
                expected.exact_content is not None
                and not isinstance(expected.exact_content, str)
            )
            or any(
                not isinstance(criterion, str)
                or not criterion.strip()
                or len(criterion) > MAX_CRITERION_LENGTH
                for criterion in expected.criteria
            )
            or (not expected.criteria and expected.exact_content is None)
            or expected.exact_content == ""
        ):
            return result(
                TaskStatus.FAILED,
                f"Expected artifact '{normalized_path}' has empty or malformed criteria.",
            )

        if require_write and normalized_path not in successful_write_paths:
            return result(
                TaskStatus.FAILED,
                f"Expected artifact '{normalized_path}' was not written successfully "
                "during this task.",
            )

        try:
            content = read_file(normalized_path)
        except WorkspaceFileNotFoundError:
            return result(
                TaskStatus.FAILED,
                f"Expected artifact '{normalized_path}' is missing.",
            )
        except WorkspaceSecurityError:
            return result(
                TaskStatus.FAILED,
                f"Expected artifact '{normalized_path}' could not be read safely.",
                security_violation=True,
            )
        except (OSError, ValueError, TypeError):
            return result(
                TaskStatus.FAILED,
                f"Expected artifact '{normalized_path}' is unreadable.",
            )

        if expected.exact_content is not None and content != expected.exact_content:
            return result(
                TaskStatus.FAILED,
                f"Expected artifact '{normalized_path}' does not match the required content.",
            )

        missing_criteria = [
            criterion for criterion in expected.criteria if criterion not in content
        ]
        if missing_criteria:
            return result(
                TaskStatus.FAILED,
                f"Expected artifact '{normalized_path}' is incomplete: "
                f"{len(missing_criteria)} required content check(s) failed.",
            )
        prior = (before_state or {}).get(normalized_path)
        prior_state = "pre-existing artifact" if prior is not None else "new artifact"
        evidence.append(f"'{normalized_path}' structurally verified ({prior_state}).")

    structural_evidence = "Structural artifact checks passed. " + " ".join(evidence)
    if not has_contract:
        structural_evidence += " No independent acceptance contract was supplied."
    return result(TaskStatus.SUCCEEDED, structural_evidence)
