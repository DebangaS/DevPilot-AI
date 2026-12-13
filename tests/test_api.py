from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from google.genai.errors import APIError

from app import main
from app.agent.models import ExecutionReport, ExpectedOutput, TaskState, TaskStatus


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
