import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.agent import planning
from app.agent.models import ExpectedOutput, TaskStatus


def _raw_task(task_id, description, dependencies):
    return {
        "task_id": task_id,
        "description": description,
        "dependencies": dependencies,
        "expected_outputs": [
            {"path": "result.txt", "criteria": ["complete"]}
        ],
    }


def test_validate_plan_builds_pending_task_state():
    tasks = planning.validate_plan(
        [
            _raw_task("first", "Create file", []),
            {
                "task_id": "second",
                "description": "Inspect file",
                "dependencies": ["first"],
                "expected_outputs": [
                    {"path": "result.txt", "criteria": ["complete"]}
                ],
            },
        ]
    )

    assert [task.task_id for task in tasks] == ["first", "second"]
    assert tasks[1].dependencies == ["first"]
    assert all(task.status is TaskStatus.PENDING for task in tasks)
    assert all(task.attempts == 0 for task in tasks)


@pytest.mark.parametrize(
    "raw_tasks",
    [
        [],
        [_raw_task("a", "A", ["missing"])],
        [
            _raw_task("a", "A", ["b"]),
            _raw_task("b", "B", ["a"]),
        ],
        [
            _raw_task("a", "A", []),
            _raw_task("a", "Duplicate", []),
        ],
        [_raw_task("a", " ", [])],
        [{**_raw_task("a", "A", []), "extra": "x"}],
        [
            _raw_task("a", "A", []),
            _raw_task(" a ", "Duplicate", []),
        ],
    ],
)
def test_validate_plan_rejects_invalid_graphs(raw_tasks):
    with pytest.raises(planning.InvalidPlanError):
        planning.validate_plan(raw_tasks)


def test_validate_plan_enforces_task_limit(monkeypatch):
    monkeypatch.setattr(planning, "MAX_TASKS_PER_PLAN", 1)
    tasks = [
        _raw_task(task_id, task_id, [])
        for task_id in ("a", "b")
    ]

    with pytest.raises(planning.InvalidPlanError, match="more than 1 tasks"):
        planning.validate_plan(tasks)


def test_generate_plan_parses_and_validates_model_response(monkeypatch):
    monkeypatch.setattr(
        planning.client.models,
        "generate_content",
        Mock(
            return_value=SimpleNamespace(
                text=json.dumps(
                    {
                        "tasks": [
                            {
                                "task_id": "create",
                                "description": "Create output",
                                "dependencies": [],
                                "expected_outputs": [
                                    {
                                        "path": "result.txt",
                                        "criteria": ["created"],
                                    }
                                ],
                            }
                        ]
                    }
                )
            )
        ),
    )

    plan = planning.generate_plan("Create an output file")

    assert len(plan) == 1
    assert plan[0].task_id == "create"
    assert plan[0].expected_outputs[0].criteria == ["created"]


@pytest.mark.parametrize(
    "expected_outputs",
    [
        None,
        [{"path": "../outside.txt", "criteria": ["done"]}],
        [{"path": "result.txt", "criteria": []}],
        [{"path": "result.txt", "criteria": [""]}],
        [{"path": "result.txt", "criteria": [], "exact_content": ""}],
        [{"path": "result.txt", "criteria": ["ok"] * 11}],
        [{"path": "result.txt", "criteria": ["x" * 2_001]}],
        [{"path": "result.txt", "criteria": ["done"], "unexpected": True}],
    ],
)
def test_validate_plan_rejects_malformed_expected_outputs(expected_outputs):
    raw_task = {
        "task_id": "task",
        "description": "Create output",
        "dependencies": [],
        "expected_outputs": expected_outputs,
    }
    with pytest.raises(planning.InvalidPlanError):
        planning.validate_plan([raw_task])


def test_validate_plan_allows_task_without_file_criteria_but_verifier_will_fail():
    task = planning.validate_plan(
        [
            {
                "task_id": "answer",
                "description": "Answer a question",
                "dependencies": [],
                "expected_outputs": [],
            }
        ]
    )[0]
    assert task.expected_outputs == []


def test_validate_plan_limits_total_expected_content_size():
    task = {
        "task_id": "large",
        "description": "Create files",
        "dependencies": [],
        "expected_outputs": [
            {"path": f"result-{index}.txt", "criteria": [], "exact_content": "x" * 40_000}
            for index in range(3)
        ],
    }

    with pytest.raises(planning.InvalidPlanError, match="criteria are too large"):
        planning.validate_plan([task])


def test_validate_plan_limits_expected_output_count():
    task = {
        "task_id": "many",
        "description": "Create files",
        "dependencies": [],
        "expected_outputs": [
            {"path": f"result-{index}.txt", "criteria": ["done"]}
            for index in range(11)
        ],
    }

    with pytest.raises(planning.InvalidPlanError, match="expected_outputs"):
        planning.validate_plan([task])


def test_acceptance_contract_is_validated_independently():
    contract = planning.validate_acceptance_contract(
        {"calculate": [ExpectedOutput("answer.txt", ["4"])]}
    )

    assert contract == {"calculate": [ExpectedOutput("answer.txt", ["4"])]}


def test_generate_plan_must_include_contract_task_ids(monkeypatch):
    generate = Mock(
        return_value=SimpleNamespace(
            text=json.dumps(
                {
                    "tasks": [
                        _raw_task("different-id", "Calculate answer", [])
                    ]
                }
            )
        )
    )
    monkeypatch.setattr(planning.client.models, "generate_content", generate)

    with pytest.raises(planning.InvalidPlanError, match="omitted task IDs"):
        planning.generate_plan(
            "Calculate 2 + 2",
            acceptance_contract={
                "calculate": [ExpectedOutput("answer.txt", ["4"])]
            },
        )

    prompt = generate.call_args.kwargs["contents"]
    assert "answer.txt" in prompt
    assert "calculate" in prompt
