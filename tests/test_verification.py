from app.agent import verification
from app.agent.models import ExpectedOutput, TaskState, TaskStatus
from app.tools import filesystem


def _task() -> TaskState:
    return TaskState(
        "write",
        "Create a summary file",
        expected_outputs=[
            ExpectedOutput(
                "reports/summary.txt",
                ["Revenue: 42", "Status: complete"],
            )
        ],
    )


def test_missing_expected_file_fails_even_if_directory_was_listed(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "unrelated.txt").write_text("Revenue: 42", encoding="utf-8")

    result = verification.verify_task(
        "Create summary",
        _task(),
        "I created the file",
        successful_write_paths={"reports/summary.txt"},
    )

    assert result.status is TaskStatus.FAILED
    assert "missing" in result.evidence


def test_incorrect_expected_file_content_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    target = tmp_path / "reports" / "summary.txt"
    target.parent.mkdir()
    target.write_text("Revenue: 7\nStatus: complete", encoding="utf-8")

    result = verification.verify_task(
        "Create summary", _task(), "Done", successful_write_paths={"reports/summary.txt"}
    )

    assert result.status is TaskStatus.FAILED
    assert "content check" in result.evidence
    assert "Revenue: 7" not in result.evidence


def test_incomplete_expected_file_content_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    target = tmp_path / "reports" / "summary.txt"
    target.parent.mkdir()
    target.write_text("Revenue: 42", encoding="utf-8")

    result = verification.verify_task(
        "Create summary", _task(), "Done", successful_write_paths={"reports/summary.txt"}
    )

    assert result.status is TaskStatus.FAILED
    assert "incomplete" in result.evidence
    assert "Status: complete" not in result.evidence


def test_unrelated_existing_file_cannot_verify_expected_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    (tmp_path / "unrelated.txt").write_text(
        "Revenue: 42\nStatus: complete", encoding="utf-8"
    )

    result = verification.verify_task(
        "Create summary", _task(), "Done", successful_write_paths={"reports/summary.txt"}
    )

    assert result.status is TaskStatus.FAILED
    assert "reports/summary.txt" in result.evidence


def test_gemini_completion_claim_cannot_override_python_file_check(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)

    result = verification.verify_task(
        "Create summary",
        _task(),
        '{"status":"succeeded","evidence":"I verified it."}',
        successful_write_paths={"reports/summary.txt"},
    )

    assert result.status is TaskStatus.FAILED
    assert "missing" in result.evidence


def test_task_without_objective_criteria_cannot_succeed():
    task = TaskState("answer", "Answer a question")

    result = verification.verify_task("Answer", task, "Done")

    assert result.status is TaskStatus.UNVERIFIED
    assert result.acceptance_status is TaskStatus.UNVERIFIED
    assert "No independent acceptance contract" in result.evidence


def test_valid_expected_artifact_passes_without_disclosing_contents(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    target = tmp_path / "reports" / "summary.txt"
    target.parent.mkdir()
    target.write_text("Revenue: 42\nStatus: complete", encoding="utf-8")

    result = verification.verify_task(
        "Create summary", _task(), "Done", successful_write_paths={"reports/summary.txt"}
    )

    assert result.status is TaskStatus.UNVERIFIED
    assert result.structural_status is TaskStatus.SUCCEEDED
    assert result.acceptance_status is TaskStatus.UNVERIFIED
    assert "reports/summary.txt" in result.evidence
    assert "Revenue: 42" not in result.evidence


def test_exact_content_expectation_is_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    (tmp_path / "exact.txt").write_text("expected", encoding="utf-8")
    task = TaskState(
        "exact",
        "Write exact content",
        expected_outputs=[ExpectedOutput("exact.txt", [], exact_content="expected")],
    )

    result = verification.verify_task(
        "Write exact", task, "Done", successful_write_paths={"exact.txt"}
    )
    assert result.status is TaskStatus.UNVERIFIED
    assert result.structural_status is TaskStatus.SUCCEEDED
    assert result.acceptance_status is TaskStatus.UNVERIFIED


def test_planner_placeholder_cannot_verify_requested_calculation(monkeypatch):
    task = TaskState(
        "calculate",
        "Calculate 2 + 2",
        expected_outputs=[ExpectedOutput("answer.txt", ["placeholder"])],
    )
    monkeypatch.setattr(verification, "read_file", lambda _path: "placeholder")

    result = verification.verify_task(
        "Calculate 2 + 2",
        task,
        "Wrote placeholder",
        successful_write_paths={"answer.txt"},
        acceptance_outputs=[ExpectedOutput("answer.txt", ["4"])],
    )

    assert result.status is TaskStatus.FAILED
    assert result.structural_status is TaskStatus.FAILED
    assert result.acceptance_status is TaskStatus.FAILED
    assert "content check" in result.evidence


def test_planner_artifact_path_cannot_override_caller_contract(monkeypatch):
    task = TaskState(
        "calculate",
        "Calculate 2 + 2",
        expected_outputs=[ExpectedOutput("planner-output.txt", ["placeholder"])],
    )
    inspected: list[str] = []

    def read_file(path: str) -> str:
        inspected.append(path)
        return "4"

    monkeypatch.setattr(verification, "read_file", read_file)

    result = verification.verify_task(
        "Calculate 2 + 2",
        task,
        "Wrote answer",
        successful_write_paths={"answer.txt"},
        acceptance_outputs=[ExpectedOutput("answer.txt", ["4"])],
    )

    assert result.status is TaskStatus.SUCCEEDED
    assert result.structural_status is TaskStatus.SUCCEEDED
    assert result.acceptance_status is TaskStatus.SUCCEEDED
    assert inspected == ["answer.txt"]


def test_planner_only_criteria_can_only_produce_unverified(monkeypatch):
    task = TaskState(
        "calculate",
        "Calculate 2 + 2",
        expected_outputs=[ExpectedOutput("answer.txt", ["placeholder"])],
    )
    monkeypatch.setattr(verification, "read_file", lambda _path: "placeholder")

    result = verification.verify_task(
        "Calculate 2 + 2",
        task,
        "Done",
        successful_write_paths={"answer.txt"},
    )

    assert result.status is TaskStatus.UNVERIFIED
    assert result.structural_status is TaskStatus.SUCCEEDED
    assert result.acceptance_status is TaskStatus.UNVERIFIED


def test_empty_exact_content_is_rejected_even_for_an_empty_file(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    task = TaskState(
        "empty",
        "Create an empty file",
        expected_outputs=[ExpectedOutput("empty.txt", [], exact_content="")],
    )

    result = verification.verify_task(
        "Create an empty file", task, "Done", successful_write_paths={"empty.txt"}
    )

    assert result.status is TaskStatus.FAILED
    assert "empty or malformed criteria" in result.evidence


def test_empty_required_criteria_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    task = TaskState(
        "empty-criteria",
        "Create an output",
        expected_outputs=[ExpectedOutput("output.txt", ["   "])],
    )

    result = verification.verify_task(
        "Create output", task, "Done", successful_write_paths={"output.txt"}
    )

    assert result.status is TaskStatus.FAILED
    assert "empty or malformed criteria" in result.evidence


def test_credential_artifact_is_rejected_without_reading_it(monkeypatch):
    def unexpected_read(*_args, **_kwargs):
        raise AssertionError("sensitive artifact content must not be read")

    monkeypatch.setattr(verification, "read_file", unexpected_read)
    task = TaskState(
        "credential",
        "Inspect a credential file",
        expected_outputs=[ExpectedOutput(".env", ["API_KEY"])],
    )

    result = verification.verify_task(
        "Inspect credential", task, "Done", successful_write_paths={".env"}
    )

    assert result.status is TaskStatus.FAILED
    assert result.security_violation is True
    assert "Credential-bearing files" in result.evidence


def test_preexisting_file_without_successful_write_cannot_verify(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    target = tmp_path / "reports" / "summary.txt"
    target.parent.mkdir()
    target.write_text("Revenue: 42\nStatus: complete", encoding="utf-8")

    result = verification.verify_task("Create summary", _task(), "Done")

    assert result.status is TaskStatus.FAILED
    assert "not written successfully" in result.evidence
