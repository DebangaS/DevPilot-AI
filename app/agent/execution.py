"""Sequential, bounded autonomous plan execution."""

from collections.abc import Set as AbstractSet

from google.genai.errors import APIError

from app.agent.agent import run_agent
from app.agent.models import ExecutionReport, ExpectedOutput, TaskState, TaskStatus
from app.agent.planning import (
    MAX_TASKS_PER_PLAN,
    InvalidPlanError,
    generate_plan,
    validate_acceptance_contract,
    validate_plan,
)
from app.agent.redaction import redact_text
from app.agent.verification import capture_artifact_state, verify_task
from app.tools.filesystem import WorkspaceSecurityError
from app.tools.outcomes import ToolOutcomeKind

MAX_TASK_RETRIES = 2
MAX_TASK_EXECUTIONS = MAX_TASKS_PER_PLAN * (MAX_TASK_RETRIES + 1)


def _is_security_violation(run_result: object) -> bool:
    observations = getattr(run_result, "tool_observations", [])
    return any(
        getattr(item, "outcome", None) is ToolOutcomeKind.SECURITY_DENIED
        or getattr(item, "security_denied", False)
        for item in observations
    )


def _recoverable_api_error(error: APIError) -> bool:
    status = error.code
    return status == 429 or (isinstance(status, int) and 500 <= status <= 599)


def _ordered_tasks(tasks: list[TaskState]) -> list[TaskState]:
    """Return a stable dependency order after validating the graph."""
    task_by_id = {task.task_id: task for task in tasks}
    ordered: list[TaskState] = []
    visited: set[str] = set()

    def visit(task: TaskState) -> None:
        if task.task_id in visited:
            return
        visited.add(task.task_id)
        for dependency in task.dependencies:
            visit(task_by_id[dependency])
        ordered.append(task)

    for task in tasks:
        visit(task)
    return ordered


def _task_prompt(objective: str, task: TaskState, completed: list[TaskState]) -> str:
    context = "\n".join(
        f"- {item.task_id}: {item.description}; result: {item.output[:500]}"
        for item in completed
        if item.status is TaskStatus.SUCCEEDED or _dependency_satisfied(item)
    )
    contract = ""
    if task.acceptance_outputs:
        contract = "\nCaller acceptance outputs (authoritative paths and criteria):\n" + "\n".join(
            f"- {item.path}: {item.exact_content if item.exact_content is not None else '; '.join(item.criteria)}"
            for item in task.acceptance_outputs
        )
    return (
        f"Overall objective: {objective}\n"
        f"Current task ({task.task_id}): {task.description}\n"
        f"Dependencies: {', '.join(task.dependencies) or 'none'}\n"
        f"Completed task context:\n{context or 'none'}{contract}"
    )


def _dependency_satisfied(task: TaskState) -> bool:
    return task.status is TaskStatus.SUCCEEDED or (
        task.status is TaskStatus.UNVERIFIED
        and task.structural_status is TaskStatus.SUCCEEDED
    )


def _report_status(tasks: list[TaskState]) -> TaskStatus:
    if all(task.status is TaskStatus.SUCCEEDED for task in tasks):
        return TaskStatus.SUCCEEDED
    if any(
        task.status in {TaskStatus.FAILED, TaskStatus.SKIPPED, TaskStatus.PARTIAL}
        for task in tasks
    ):
        if any(
            task.status in {TaskStatus.SUCCEEDED, TaskStatus.UNVERIFIED, TaskStatus.PARTIAL}
            for task in tasks
        ):
            return TaskStatus.PARTIAL
        return TaskStatus.FAILED
    if any(task.status is TaskStatus.UNVERIFIED for task in tasks):
        return TaskStatus.UNVERIFIED
    if any(task.status in {TaskStatus.SUCCEEDED, TaskStatus.PARTIAL} for task in tasks):
        return TaskStatus.PARTIAL
    return TaskStatus.FAILED


def execute_plan(
    objective: str,
    proposed_tasks: list[TaskState],
    *,
    authorized_overwrites: AbstractSet[str],
    acceptance_contract: dict[str, list[ExpectedOutput]] | None = None,
) -> ExecutionReport:
    """Validate and execute a plan sequentially with bounded retries."""
    tasks = validate_plan(
        [
            {
                "task_id": task.task_id,
                "description": task.description,
                "dependencies": task.dependencies,
                "expected_outputs": [
                    {
                        "path": expected.path,
                        "criteria": expected.criteria,
                        **(
                            {"exact_content": expected.exact_content}
                            if expected.exact_content is not None
                            else {}
                        ),
                    }
                    for expected in task.expected_outputs
                ],
            }
            for task in proposed_tasks
        ]
    )
    validated_contract = validate_acceptance_contract(acceptance_contract)
    task_ids = {task.task_id for task in tasks}
    if set(validated_contract) - task_ids:
        raise InvalidPlanError("Acceptance contract references an unknown task ID.")
    for task in tasks:
        task.acceptance_outputs = validated_contract.get(task.task_id, [])

    execution_order = _ordered_tasks(tasks)
    completed: list[TaskState] = []
    successful_write_paths: dict[str, set[str]] = {}
    artifact_state_before: dict[str, dict[str, str | None]] = {}
    execution_count = 0
    report_errors: list[str] = []

    for task in execution_order:
        failed_dependencies = [
            dependency
            for dependency in task.dependencies
            if not _dependency_satisfied(
                next(item for item in tasks if item.task_id == dependency)
            )
        ]
        if failed_dependencies:
            task.status = TaskStatus.SKIPPED
            reason = (
                "Skipped because dependencies did not succeed: "
                + ", ".join(failed_dependencies)
            )
            task.errors.append(reason)
            summary = f"Task {task.task_id} skipped because dependencies failed."
            if summary not in report_errors:
                report_errors.append(summary)
            continue

        if execution_count >= MAX_TASK_EXECUTIONS:
            task.status = TaskStatus.SKIPPED
            reason = "Skipped because the execution limit was reached."
            task.errors.append(reason)
            summary = f"Task {task.task_id} skipped because the execution limit was reached."
            if summary not in report_errors:
                report_errors.append(summary)
            continue

        try:
            artifact_state_before[task.task_id] = capture_artifact_state(task)
        except WorkspaceSecurityError:
            task.status = TaskStatus.FAILED
            task.errors.append("Artifact state could not be inspected safely.")
            report_errors.append(f"Task {task.task_id} was blocked by workspace security policy.")
            continue
        except (OSError, ValueError):
            task.status = TaskStatus.FAILED
            task.errors.append("Artifact state could not be inspected before execution.")
            report_errors.append(f"Task {task.task_id} could not inspect its expected artifacts.")
            continue

        task.status = TaskStatus.RUNNING
        successful_write_paths[task.task_id] = set()
        for attempt_index in range(MAX_TASK_RETRIES + 1):
            if execution_count >= MAX_TASK_EXECUTIONS:
                task.status = TaskStatus.FAILED
                task.errors.append("Execution limit reached before retry.")
                break
            execution_count += 1
            task.attempts += 1
            task.status = TaskStatus.RUNNING
            try:
                run_result = run_agent(
                    _task_prompt(objective, task, completed),
                    authorized_overwrites=authorized_overwrites,
                )
                task.output = redact_text(run_result.output)
                if _is_security_violation(run_result):
                    task.status = TaskStatus.FAILED
                    task.errors.append("A tool request was blocked by security policy.")
                    break

                for observation in run_result.tool_observations:
                    if (
                        observation.name == "write_file"
                        and observation.outcome is ToolOutcomeKind.SUCCEEDED
                        and observation.normalized_path is not None
                    ):
                        successful_write_paths[task.task_id].add(
                            observation.normalized_path
                        )

                verification = verify_task(
                    objective,
                    task,
                    task.output,
                    authorized_overwrites=frozenset(authorized_overwrites),
                    successful_write_paths=successful_write_paths[task.task_id],
                    before_state=artifact_state_before[task.task_id],
                    acceptance_outputs=(task.acceptance_outputs or None),
                )
                if task.acceptance_outputs:
                    if (
                        verification.status is TaskStatus.SUCCEEDED
                        and verification.acceptance_status is not TaskStatus.SUCCEEDED
                    ):
                        verification.status = TaskStatus.UNVERIFIED
                else:
                    if verification.status is TaskStatus.SUCCEEDED:
                        verification.status = TaskStatus.UNVERIFIED
                    verification.acceptance_status = TaskStatus.UNVERIFIED
                task.status = verification.status
                task.structural_status = verification.structural_status
                task.acceptance_status = verification.acceptance_status
                task.verification_evidence = verification.evidence
                if task.status in {TaskStatus.SUCCEEDED, TaskStatus.UNVERIFIED}:
                    break
                task.errors.append("Task verification did not confirm full completion.")
                if verification.security_violation:
                    task.status = TaskStatus.FAILED
                    task.errors.append("Verification was blocked by workspace security policy.")
                    break
            except APIError as error:
                recoverable = _recoverable_api_error(error)
                status_code = error.code
                message = (
                    f"Temporary Gemini service failure (HTTP {status_code})."
                    if recoverable and isinstance(status_code, int)
                    else "Gemini request failed."
                )
                task.errors.append(message)
                task.status = TaskStatus.FAILED
                if not recoverable:
                    break
            except TimeoutError:
                task.errors.append("Gemini request timed out.")
                task.status = TaskStatus.FAILED
            except ConnectionError:
                task.errors.append("Gemini connection failed.")
                task.status = TaskStatus.FAILED

            if attempt_index >= MAX_TASK_RETRIES:
                break

        if task.status in {TaskStatus.SUCCEEDED, TaskStatus.UNVERIFIED}:
            completed.append(task)
            if task.status is TaskStatus.UNVERIFIED:
                task.errors.append(
                    "Task is structurally checked but has no independent acceptance result."
                )
                report_errors.append(f"Task {task.task_id} is unverified.")
        elif task.errors:
            report_errors.append(f"Task {task.task_id} did not complete successfully.")

    # Recheck artifacts after all tasks, including structurally complete but
    # unverified tasks, so a missing file is still reported as a failure.
    for task in execution_order:
        if task.status not in {TaskStatus.SUCCEEDED, TaskStatus.UNVERIFIED}:
            continue
        final_check = verify_task(
            objective,
            task,
            task.output,
            successful_write_paths=successful_write_paths.get(task.task_id, set()),
            before_state=artifact_state_before.get(task.task_id, {}),
            require_write=False,
            acceptance_outputs=(task.acceptance_outputs or None),
        )
        if final_check.status is not TaskStatus.SUCCEEDED:
            task.status = final_check.status
            if task.status is TaskStatus.UNVERIFIED and task.acceptance_outputs:
                task.status = TaskStatus.UNVERIFIED
            task.verification_evidence = final_check.evidence
            task.structural_status = final_check.structural_status
            task.acceptance_status = final_check.acceptance_status
            if task.status is TaskStatus.FAILED:
                task.errors.append("Final artifact state no longer satisfies verification.")
            if final_check.security_violation:
                task.errors.append("Final verification was blocked by workspace security policy.")
            summary = f"Task {task.task_id} failed final artifact verification."
            if task.status is TaskStatus.FAILED and summary not in report_errors:
                report_errors.append(summary)

    # A dependent may have passed its own artifact check before a prerequisite
    # failed the final recheck. Propagate that invalidation in dependency order.
    for task in execution_order:
        if task.status not in {
            TaskStatus.SUCCEEDED,
            TaskStatus.UNVERIFIED,
            TaskStatus.PARTIAL,
        }:
            continue
        failed_dependencies = [
            dependency
            for dependency in task.dependencies
            if not _dependency_satisfied(
                next(item for item in tasks if item.task_id == dependency)
            )
        ]
        if failed_dependencies:
            task.status = TaskStatus.FAILED
            reason = (
                "Task could not remain successful because dependencies failed final "
                "verification: "
                + ", ".join(failed_dependencies)
            )
            if reason not in task.errors:
                task.errors.append(reason)
            summary = f"Task {task.task_id} failed because a dependency failed final verification."
            if summary not in report_errors:
                report_errors.append(summary)

    return ExecutionReport(
        objective=objective,
        tasks=tasks,
        status=_report_status(tasks),
        errors=report_errors,
        verification_scope=(
            "caller_acceptance_contract_with_structural_checks"
            if validated_contract
            else "structural_checks_only_unverified"
        ),
    )


def run_autonomous(
    objective: str,
    *,
    authorized_overwrites: AbstractSet[str],
    acceptance_contract: dict[str, list[ExpectedOutput]] | None = None,
) -> ExecutionReport:
    """Generate one validated plan and execute it within fixed limits."""
    validated_contract = validate_acceptance_contract(acceptance_contract)
    tasks = generate_plan(objective, acceptance_contract=validated_contract)
    return execute_plan(
        objective,
        tasks,
        authorized_overwrites=authorized_overwrites,
        acceptance_contract=validated_contract,
    )
