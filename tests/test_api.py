import sqlite3
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from google.genai.errors import APIError

from app import main
from app.agent.models import ExecutionReport, ExpectedOutput, TaskState, TaskStatus


@pytest.fixture(autouse=True)
def use_temporary_history_database(monkeypatch, tmp_path):
    monkeypatch.setattr(
        main.task_history, "HISTORY_DB_PATH", tmp_path / "history.sqlite3"
    )


def test_chat_endpoint_keeps_existing_response_shape(monkeypatch):
    ask = Mock(return_value="Hello")
    monkeypatch.setattr(main, "ask_agent", ask)

    response = main.chat(main.ChatRequest(message="Hi"))

    assert response == {"response": "Hello"}
    ask.assert_called_once_with("Hi")


def test_autonomous_endpoint_returns_structured_report(monkeypatch):
    report = ExecutionReport(
        "Create a report",
        [
            TaskState(
                "create",
                "Create report",
                acceptance_outputs=[ExpectedOutput("reports/summary.txt", ["complete"])],
                status=TaskStatus.SUCCEEDED,
                structural_status=TaskStatus.SUCCEEDED,
                acceptance_status=TaskStatus.SUCCEEDED,
            )
        ],
        TaskStatus.SUCCEEDED,
        verification_scope="caller_acceptance_contract_with_structural_checks",
    )
    run = Mock(return_value=report)
    monkeypatch.setattr(main, "run_autonomous", run)

    response = main.autonomous(
        main.AutonomousRequest(
            objective="Create a report",
            acceptance_contract={
                "create": [
                    {"path": "reports/summary.txt", "criteria": ["complete"]}
                ]
            },
        )
    )

    assert response["status"] == "succeeded"
    assert response["verification_scope"] == "caller_acceptance_contract_with_structural_checks"
    assert response["tasks"][0]["task_id"] == "create"
    assert run.call_args.kwargs["authorized_overwrites"] == frozenset()
    assert run.call_args.kwargs["acceptance_contract"] == {
        "create": [ExpectedOutput("reports/summary.txt", ["complete"])]
    }


def test_api_downgrades_planner_only_success_to_unverified(monkeypatch):
    report = ExecutionReport(
        "Calculate 2 + 2",
        [
            TaskState(
                "calculate",
                "Calculate 2 + 2",
                status=TaskStatus.SUCCEEDED,
                structural_status=TaskStatus.SUCCEEDED,
            )
        ],
        TaskStatus.SUCCEEDED,
    )
    monkeypatch.setattr(main, "run_autonomous", Mock(return_value=report))

    response = main.autonomous(main.AutonomousRequest(objective="Calculate 2 + 2"))

    assert response["status"] == TaskStatus.UNVERIFIED
    assert response["tasks"][0]["status"] == TaskStatus.UNVERIFIED
    assert response["tasks"][0]["acceptance_status"] == TaskStatus.UNVERIFIED


def test_acceptance_contract_rejects_empty_criteria():
    with pytest.raises(ValueError):
        main.AutonomousRequest(
            objective="Calculate 2 + 2",
            acceptance_contract={
                "calculate": [{"path": "answer.txt", "criteria": ["  "]}]
            },
        )


def test_chat_api_rejects_caller_supplied_overwrite_grant(monkeypatch):
    ask = Mock(return_value="No overwrite")
    monkeypatch.setattr(main, "ask_agent", ask)
    client = TestClient(main.app, client=("127.0.0.1", 12_345))

    response = client.post(
        "/chat",
        json={"message": "Replace important.txt", "authorized_overwrites": ["important.txt"]},
    )

    assert response.status_code == 422
    ask.assert_not_called()


def test_autonomous_api_rejects_caller_supplied_overwrite_grant(monkeypatch):
    run = Mock()
    monkeypatch.setattr(main, "run_autonomous", run)
    client = TestClient(main.app, client=("127.0.0.1", 12_345))

    response = client.post(
        "/autonomous",
        json={
            "objective": "Replace important.txt",
            "authorized_overwrites": ["important.txt"],
        },
    )

    assert response.status_code == 422
    run.assert_not_called()


def test_api_rejects_non_loopback_clients(monkeypatch):
    ask = Mock(return_value="Should not run")
    monkeypatch.setattr(main, "ask_agent", ask)
    client = TestClient(main.app, client=("192.0.2.20", 12_345))

    response = client.get("/")

    assert response.status_code == 403
    assert response.json() == {"detail": "Local access only."}
    ask.assert_not_called()


def test_completed_autonomous_run_is_saved_after_redaction(monkeypatch):
    secret_objective = "Summarize API_KEY=objective-secret"
    report = ExecutionReport(
        secret_objective,
        [
            TaskState(
                "summarize",
                "Summarize credentials",
                status=TaskStatus.UNVERIFIED,
                output="password=task-secret",
            )
        ],
        TaskStatus.UNVERIFIED,
    )
    monkeypatch.setattr(main, "run_autonomous", Mock(return_value=report))

    response = main.autonomous(main.AutonomousRequest(objective=secret_objective))
    history = main.task_history.list_runs()

    assert len(history) == 1
    assert history[0]["run_id"]
    assert history[0]["timestamp"]
    assert history[0]["status"] == "unverified"
    assert history[0]["report"] == response
    assert "objective-secret" not in str(history)
    assert "task-secret" not in str(history)


def test_history_endpoint_applies_default_and_maximum_limits(monkeypatch):
    records = [{"run_id": str(index)} for index in range(25)]
    list_runs = Mock(return_value=records)
    monkeypatch.setattr(main.task_history, "list_runs", list_runs)
    client = TestClient(main.app, client=("127.0.0.1", 12_345))

    default_response = client.get("/history")
    max_response = client.get("/history?limit=100")
    too_many_response = client.get("/history?limit=101")

    assert default_response.status_code == 200
    assert list_runs.call_args_list[0].args == (20,)
    assert max_response.status_code == 200
    assert list_runs.call_args_list[1].args == (100,)
    assert too_many_response.status_code == 422
    assert list_runs.call_count == 2


def test_history_endpoint_returns_empty_without_creating_storage(monkeypatch, tmp_path):
    database = tmp_path / "missing" / "history.sqlite3"
    monkeypatch.setattr(main.task_history, "HISTORY_DB_PATH", database)
    client = TestClient(main.app, client=("127.0.0.1", 12_345))

    response = client.get("/history")

    assert response.status_code == 200
    assert response.json() == {"runs": []}
    assert not database.parent.exists()
    assert not database.exists()


def test_autonomous_report_survives_history_persistence_failure(
    monkeypatch, caplog
):
    report = ExecutionReport(
        "Create report",
        [
            TaskState(
                "create",
                "Create report",
                status=TaskStatus.SUCCEEDED,
                acceptance_status=TaskStatus.SUCCEEDED,
            )
        ],
        TaskStatus.SUCCEEDED,
    )
    run = Mock(return_value=report)
    monkeypatch.setattr(main, "run_autonomous", run)
    monkeypatch.setattr(
        main.task_history,
        "save_run",
        Mock(side_effect=sqlite3.OperationalError("database locked")),
    )

    response = main.autonomous(main.AutonomousRequest(objective="Create report"))

    assert response["status"] == TaskStatus.SUCCEEDED
    assert "persistence_warning" in response
    assert "could not be saved" in response["persistence_warning"]
    assert "could not be saved" in caplog.text
    run.assert_called_once()


def test_autonomous_endpoint_hides_invalid_plan_details(monkeypatch):
    monkeypatch.setattr(
        main,
        "run_autonomous",
        Mock(side_effect=main.InvalidPlanError("sensitive malformed output")),
    )

    with pytest.raises(HTTPException) as caught:
        main.autonomous(main.AutonomousRequest(objective="Create a report"))

    assert caught.value.status_code == 422
    assert "sensitive" not in caught.value.detail


def test_autonomous_endpoint_hides_provider_errors(monkeypatch):
    monkeypatch.setattr(
        main,
        "run_autonomous",
        Mock(side_effect=APIError(503, {"message": "secret provider details"})),
    )

    with pytest.raises(HTTPException) as caught:
        main.autonomous(main.AutonomousRequest(objective="Create a report"))

    assert caught.value.status_code == 502
    assert "secret" not in caught.value.detail


def test_autonomous_request_rejects_blank_objective():
    with pytest.raises(ValueError):
        main.AutonomousRequest(objective="   ")
