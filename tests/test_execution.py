from unittest.mock import Mock

import pytest
from google.genai.errors import APIError

from app.agent import execution, verification
from app.agent.models import (
    AgentRunResult,
    ExpectedOutput,
    TaskState,
    TaskStatus,
    ToolObservation,
    VerificationResult,
)
from app.agent.planning import InvalidPlanError
from app.tools import filesystem, registry
from app.tools.outcomes import ToolOutcomeKind


@pytest.fixture
def isolated_workspace(monkeypatch, tmp_path):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    monkeypatch.setattr(registry, "WORKSPACE", tmp_path)
    return tmp_path


def _task(
    task_id: str,
    description: str,
    dependencies: list[str] | None = None,
    *,
    path: str = "result.txt",
    criteria: list[str] | None = None,
) -> TaskState:
    return TaskState(
        task_id,
        description,
        dependencies or [],
        expected_outputs=[ExpectedOutput(path, criteria or ["complete"])],
    )


def _written_result(output: str = "Created") -> AgentRunResult:
    return AgentRunResult(
        output,
        [
            ToolObservation(
                "write_file",
                "File saved: result.txt",
                ToolOutcomeKind.SUCCEEDED,
                "result.txt",
            )
        ],
    )


def _successful_verification(*_args, **_kwargs):
    return VerificationResult(
        TaskStatus.SUCCEEDED,
        "Acceptance contract checked.",
        structural_status=TaskStatus.SUCCEEDED,
        acceptance_status=TaskStatus.SUCCEEDED,
    )


def _contract(*task_ids: str) -> dict[str, list[ExpectedOutput]]:
    return {
        task_id: [ExpectedOutput("result.txt", ["complete"])]
        for task_id in task_ids
    }


def test_execute_plan_runs_dependencies_first_and_sequentially(
    monkeypatch, isolated_workspace
):
    del isolated_workspace
    run = Mock(side_effect=[_written_result(), _written_result("Inspected")])
    monkeypatch.setattr(execution, "run_agent", run)
    monkeypatch.setattr(execution, "verify_task", _successful_verification)
    tasks = [_task("second", "Inspect the output", ["first"]), _task("first", "Create it")]

    report = execution.execute_plan(
        "Build output",
        tasks,
        authorized_overwrites=set(),
        acceptance_contract=_contract("first", "second"),
    )

    assert [
        call.args[0].split("Current task (")[1].split("):")[0]
        for call in run.call_args_list
    ] == ["first", "second"]
    assert all(task.status is TaskStatus.SUCCEEDED for task in report.tasks)
    assert [task.attempts for task in report.tasks] == [1, 1]
    assert report.status is TaskStatus.SUCCEEDED
    assert report.verification_scope == "caller_acceptance_contract_with_structural_checks"
    assert "first" in run.call_args_list[1].args[0]


def test_execute_plan_skips_dependents_after_failure(
    monkeypatch, isolated_workspace
):
    del isolated_workspace
    run = Mock(return_value=AgentRunResult("Could not create"))
    verify = Mock(return_value=VerificationResult(TaskStatus.FAILED, "File missing."))
    monkeypatch.setattr(execution, "run_agent", run)
    monkeypatch.setattr(execution, "verify_task", verify)
    monkeypatch.setattr(execution, "MAX_TASK_RETRIES", 0)

    report = execution.execute_plan(
        "Build output",
        [_task("second", "Inspect", ["first"]), _task("first", "Create")],
        authorized_overwrites=set(),
    )

    by_id = {task.task_id: task for task in report.tasks}
    assert by_id["first"].status is TaskStatus.FAILED
    assert by_id["second"].status is TaskStatus.SKIPPED
    assert by_id["second"].attempts == 0
    assert any("second skipped because dependencies failed" in error for error in report.errors)
    assert run.call_count == 1


def test_execute_plan_retries_partial_results_at_most_twice(
    monkeypatch, isolated_workspace
):
    del isolated_workspace
    run = Mock(return_value=_written_result("Partially done"))
    verify = Mock(return_value=VerificationResult(TaskStatus.PARTIAL, "Only listed."))
    monkeypatch.setattr(execution, "run_agent", run)
    monkeypatch.setattr(execution, "verify_task", verify)

    report = execution.execute_plan(
        "Build output",
        [_task("one", "Create")],
        authorized_overwrites=set(),
        acceptance_contract=_contract("one"),
    )

    assert report.tasks[0].status is TaskStatus.PARTIAL
    assert report.tasks[0].attempts == 3
    assert run.call_count == 3
    assert verify.call_count == 3


def test_execute_plan_preserves_overwrite_grants_on_each_retry(
    monkeypatch, isolated_workspace
):
    del isolated_workspace
    run = Mock(return_value=_written_result("Partially done"))
    verify = Mock(return_value=VerificationResult(TaskStatus.PARTIAL, "Not complete."))
    monkeypatch.setattr(execution, "run_agent", run)
    monkeypatch.setattr(execution, "verify_task", verify)
    grants = {"result.txt"}

    execution.execute_plan(
        "Update report", [_task("one", "Update")], authorized_overwrites=grants
    )

    assert [call.kwargs["authorized_overwrites"] for call in run.call_args_list] == [
        grants,
        grants,
        grants,
    ]


def test_execute_plan_retries_recoverable_gemini_errors(
    monkeypatch, isolated_workspace
):
    del isolated_workspace
    run = Mock(side_effect=[APIError(503, {}), _written_result()])
    monkeypatch.setattr(execution, "run_agent", run)
    monkeypatch.setattr(execution, "verify_task", _successful_verification)

    report = execution.execute_plan(
        "Build output",
        [_task("one", "Create")],
        authorized_overwrites=set(),
        acceptance_contract=_contract("one"),
    )

    task = report.tasks[0]
    assert task.status is TaskStatus.SUCCEEDED
    assert task.attempts == 2
    assert task.errors == ["Temporary Gemini service failure (HTTP 503)."]


def test_security_denial_is_not_retried_or_verified(
    monkeypatch, isolated_workspace
):
    del isolated_workspace
    run = Mock(
        return_value=AgentRunResult(
            "Blocked",
            [
                ToolObservation(
                    "write_file",
                    {"error": "Workspace security policy denied this operation."},
                    ToolOutcomeKind.SECURITY_DENIED,
                    "result.txt",
                )
            ],
        )
    )
    verify = Mock()
    monkeypatch.setattr(execution, "run_agent", run)
    monkeypatch.setattr(execution, "verify_task", verify)

    report = execution.execute_plan(
        "Update output", [_task("one", "Overwrite")], authorized_overwrites=set()
    )

    assert report.tasks[0].status is TaskStatus.FAILED
    assert report.tasks[0].attempts == 1
    assert run.call_count == 1
    assert verify.called is False


def test_security_denial_cannot_succeed_from_a_preexisting_artifact(
    monkeypatch, isolated_workspace
):
    isolated_workspace.joinpath("result.txt").write_text("complete", encoding="utf-8")
    monkeypatch.setattr(
        execution,
        "run_agent",
        Mock(
            return_value=AgentRunResult(
                "Blocked",
                [
                    ToolObservation(
                        "read_file",
                        {"error": "Workspace security policy denied this path."},
                        ToolOutcomeKind.SECURITY_DENIED,
                        "../result.txt",
                    )
                ],
            )
        ),
    )

    report = execution.execute_plan(
        "Build output", [_task("one", "Create it")], authorized_overwrites=set()
    )

    assert report.tasks[0].status is TaskStatus.FAILED
    assert report.status is TaskStatus.FAILED


def test_preexisting_matching_file_without_current_task_write_fails(
    monkeypatch, isolated_workspace
):
    isolated_workspace.joinpath("result.txt").write_text("complete", encoding="utf-8")
    monkeypatch.setattr(execution, "MAX_TASK_RETRIES", 0)
    monkeypatch.setattr(execution, "run_agent", Mock(return_value=AgentRunResult("Done")))

    report = execution.execute_plan(
        "Build output",
        [_task("one", "Create it")],
        authorized_overwrites=set(),
    )

    assert report.tasks[0].status is TaskStatus.FAILED
    assert "not written successfully" in report.tasks[0].verification_evidence
    assert report.status is TaskStatus.FAILED


def test_failed_write_does_not_verify_preexisting_matching_file(
    monkeypatch, isolated_workspace
):
    isolated_workspace.joinpath("result.txt").write_text("complete", encoding="utf-8")
    monkeypatch.setattr(execution, "MAX_TASK_RETRIES", 0)
    failed_write = AgentRunResult(
        "Could not write",
        [
            ToolObservation(
                "write_file",
                {"error": "Tool execution failed."},
                ToolOutcomeKind.FAILED,
                "result.txt",
            )
        ],
    )
    monkeypatch.setattr(execution, "run_agent", Mock(return_value=failed_write))

    report = execution.execute_plan(
        "Build output", [_task("one", "Create it")], authorized_overwrites=set()
    )

    assert report.tasks[0].status is TaskStatus.FAILED
    assert "not written successfully" in report.tasks[0].verification_evidence


def test_later_task_cannot_invalidate_an_earlier_verified_artifact(
    monkeypatch, isolated_workspace
):
    first = _task("first", "Write first", path="shared.txt", criteria=["first"])
    second = _task("second", "Write second", path="shared.txt", criteria=["second"])

    def run(prompt, *, authorized_overwrites):
        value = "first" if "Current task (first)" in prompt else "second"
        filesystem.write_file(
            "shared.txt", value, allow_overwrite="shared.txt" in authorized_overwrites
        )
        return AgentRunResult(
            "Saved",
            [
                ToolObservation(
                    "write_file",
                    "File saved: shared.txt",
                    ToolOutcomeKind.SUCCEEDED,
                    "shared.txt",
                )
            ],
        )

    monkeypatch.setattr(execution, "run_agent", run)
    report = execution.execute_plan(
        "Write shared output",
        [first, second],
        authorized_overwrites={"shared.txt"},
        acceptance_contract={
            "first": [ExpectedOutput("shared.txt", ["first"])],
            "second": [ExpectedOutput("shared.txt", ["second"])],
        },
    )

    by_id = {task.task_id: task for task in report.tasks}
    assert by_id["first"].status is TaskStatus.FAILED
    assert by_id["second"].status is TaskStatus.SUCCEEDED
    assert report.status is TaskStatus.PARTIAL
    assert any("final artifact verification" in error for error in report.errors)


def test_final_prerequisite_failure_propagates_to_dependent_task(
    monkeypatch, isolated_workspace
):
    del isolated_workspace
    prerequisite = _task(
        "prerequisite", "Create source", path="source.txt", criteria=["ready"]
    )
    dependent = _task(
        "dependent",
        "Create summary",
        ["prerequisite"],
        path="summary.txt",
        criteria=["done"],
    )

    def run(prompt, **_kwargs):
        if "Current task (prerequisite)" in prompt:
            return AgentRunResult(
                "Created source",
                [
                    ToolObservation(
                        "write_file", "saved", ToolOutcomeKind.SUCCEEDED, "source.txt"
                    )
                ],
            )
        return AgentRunResult(
            "Created summary",
            [
                ToolObservation(
                    "write_file", "saved", ToolOutcomeKind.SUCCEEDED, "summary.txt"
                )
            ],
        )

    def verify(_objective, task, _output, **kwargs):
        # Model an artifact that passed its task check, then became invalid
        # before the final recheck. The dependent artifact remains valid itself.
        if kwargs.get("require_write", True):
            return VerificationResult(
                TaskStatus.SUCCEEDED,
                "Acceptance contract checked.",
                structural_status=TaskStatus.SUCCEEDED,
                acceptance_status=TaskStatus.SUCCEEDED,
            )
        if task.task_id == "prerequisite":
            return VerificationResult(
                TaskStatus.FAILED,
                "Expected content is missing.",
                structural_status=TaskStatus.FAILED,
                acceptance_status=TaskStatus.FAILED,
            )
        return VerificationResult(
            TaskStatus.SUCCEEDED,
            "Acceptance contract checked.",
            structural_status=TaskStatus.SUCCEEDED,
            acceptance_status=TaskStatus.SUCCEEDED,
        )

    monkeypatch.setattr(execution, "run_agent", run)
    monkeypatch.setattr(execution, "capture_artifact_state", lambda _task: {})
    monkeypatch.setattr(execution, "verify_task", verify)

    report = execution.execute_plan(
        "Create source and summary",
        [dependent, prerequisite],
        authorized_overwrites=set(),
        acceptance_contract={
            "prerequisite": [ExpectedOutput("source.txt", ["ready"])],
            "dependent": [ExpectedOutput("summary.txt", ["done"])],
        },
    )

    by_id = {task.task_id: task for task in report.tasks}
    assert by_id["prerequisite"].status is TaskStatus.FAILED
    assert by_id["dependent"].status is TaskStatus.FAILED
    assert any(
        "dependencies failed final verification" in error
        for error in by_id["dependent"].errors
    )
    assert any(
        "dependent failed because a dependency" in error
        for error in report.errors
    )
    assert report.status is TaskStatus.FAILED


def test_execution_uses_caller_artifact_path_instead_of_planner_path(
    monkeypatch, isolated_workspace
):
    del isolated_workspace
    task = _task(
        "calculate",
        "Calculate 2 + 2",
        path="planner-output.txt",
        criteria=["placeholder"],
    )
    run = Mock(
        return_value=AgentRunResult(
            "Wrote answer",
            [
                ToolObservation(
                    "write_file", "saved", ToolOutcomeKind.SUCCEEDED, "answer.txt"
                )
            ],
        )
    )
    monkeypatch.setattr(execution, "run_agent", run)
    monkeypatch.setattr(execution, "capture_artifact_state", lambda _task: {})
    monkeypatch.setattr(verification, "read_file", lambda path: "4" if path == "answer.txt" else "placeholder")

    report = execution.execute_plan(
        "Calculate 2 + 2",
        [task],
        authorized_overwrites=set(),
        acceptance_contract={
            "calculate": [ExpectedOutput("answer.txt", ["4"])],
        },
    )

    result = report.tasks[0]
    assert result.status is TaskStatus.SUCCEEDED
    assert result.expected_outputs[0].path == "planner-output.txt"
    assert result.acceptance_outputs[0].path == "answer.txt"
    assert result.acceptance_status is TaskStatus.SUCCEEDED


def test_artifact_changed_after_task_verification_fails_final_check(
    monkeypatch, isolated_workspace
):
    original_verify = verification.verify_task
    verify_count = 0

    def mutate_after_initial_check(*args, **kwargs):
        nonlocal verify_count
        result = original_verify(*args, **kwargs)
        verify_count += 1
        if verify_count == 1:
            isolated_workspace.joinpath("result.txt").write_text(
                "tampered", encoding="utf-8"
            )
        return result

    def run(_prompt, **_kwargs):
        filesystem.write_file("result.txt", "complete")
        return _written_result()

    monkeypatch.setattr(execution, "run_agent", run)
    monkeypatch.setattr(execution, "verify_task", mutate_after_initial_check)

    report = execution.execute_plan(
        "Build output", [_task("one", "Create")], authorized_overwrites=set()
    )

    assert report.tasks[0].status is TaskStatus.FAILED
    assert report.status is TaskStatus.FAILED
    assert "incomplete" in report.tasks[0].verification_evidence


def test_artifact_deleted_after_task_verification_fails_final_check(
    monkeypatch, isolated_workspace
):
    original_verify = verification.verify_task
    verify_count = 0

    def delete_after_initial_check(*args, **kwargs):
        nonlocal verify_count
        result = original_verify(*args, **kwargs)
        verify_count += 1
        if verify_count == 1:
            isolated_workspace.joinpath("result.txt").unlink()
        return result

    def run(_prompt, **_kwargs):
        filesystem.write_file("result.txt", "complete")
        return _written_result()

    monkeypatch.setattr(execution, "run_agent", run)
    monkeypatch.setattr(execution, "verify_task", delete_after_initial_check)
    report = execution.execute_plan(
        "Build output", [_task("one", "Create")], authorized_overwrites=set()
    )

    assert report.tasks[0].status is TaskStatus.FAILED
    assert report.status is TaskStatus.FAILED
    assert "is missing" in report.tasks[0].verification_evidence


def test_unrelated_criteria_are_reported_as_structural_only(
    monkeypatch, isolated_workspace
):
    del isolated_workspace
    monkeypatch.setattr(execution, "capture_artifact_state", lambda _task: {})
    monkeypatch.setattr(verification, "read_file", lambda _path: "placeholder but wrong answer")
    monkeypatch.setattr(execution, "run_agent", Mock(return_value=_written_result()))
    report = execution.execute_plan(
        "Calculate 2 + 2 and report the answer",
        [_task("one", "Create a correct answer", criteria=["placeholder"])],
        authorized_overwrites=set(),
    )

    assert report.status is TaskStatus.UNVERIFIED
    assert report.tasks[0].status is TaskStatus.UNVERIFIED
    assert report.verification_scope == "structural_checks_only_unverified"


def test_execute_plan_enforces_total_execution_limit(monkeypatch, isolated_workspace):
    del isolated_workspace
    run = Mock(side_effect=[_written_result()])
    monkeypatch.setattr(execution, "run_agent", run)
    monkeypatch.setattr(execution, "verify_task", _successful_verification)
    monkeypatch.setattr(execution, "MAX_TASK_EXECUTIONS", 1)

    report = execution.execute_plan(
        "Do two tasks",
        [_task("one", "First"), _task("two", "Second")],
        authorized_overwrites=set(),
        acceptance_contract=_contract("one", "two"),
    )

    by_id = {task.task_id: task for task in report.tasks}
    assert by_id["one"].status is TaskStatus.SUCCEEDED
    assert by_id["two"].status is TaskStatus.SKIPPED
    assert any("two skipped because the execution limit" in error for error in report.errors)
    assert run.call_count == 1


def test_execute_plan_rejects_invalid_plan_before_running(monkeypatch):
    run = Mock()
    monkeypatch.setattr(execution, "run_agent", run)
    cyclic = [
        _task("one", "First", ["two"]),
        _task("two", "Second", ["one"]),
    ]

    with pytest.raises(InvalidPlanError):
        execution.execute_plan("Invalid", cyclic, authorized_overwrites=set())

    assert run.called is False
