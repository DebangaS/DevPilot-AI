"""Gemini plan generation and local plan validation."""

import json
from typing import Any

from google.genai import types

from app.agent.agent import client, model
from app.agent.models import ExpectedOutput, TaskState
from app.tools.filesystem import normalize_workspace_relative_path

MAX_TASKS_PER_PLAN = 20
MAX_EXPECTED_OUTPUTS_PER_TASK = 10
MAX_CRITERIA_PER_OUTPUT = 10
MAX_EXPECTATION_CHARS_PER_PLAN = 100_000
MAX_EXACT_CONTENT_LENGTH = 50_000


class InvalidPlanError(ValueError):
    """Raised when a generated plan is malformed or unsafe to execute."""


_PLAN_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "tasks": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "task_id": types.Schema(type=types.Type.STRING),
                    "description": types.Schema(type=types.Type.STRING),
                    "dependencies": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                    ),
                    "expected_outputs": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "path": types.Schema(type=types.Type.STRING),
                                "criteria": types.Schema(
                                    type=types.Type.ARRAY,
                                    items=types.Schema(type=types.Type.STRING),
                                ),
                                "exact_content": types.Schema(type=types.Type.STRING),
                            },
                            required=["path", "criteria"],
                        ),
                    ),
                },
                required=[
                    "task_id",
                    "description",
                    "dependencies",
                    "expected_outputs",
                ],
            ),
        )
    },
    required=["tasks"],
)


def validate_plan(raw_tasks: Any) -> list[TaskState]:
    """Validate task structure, references, and acyclic dependencies."""
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise InvalidPlanError("Plan must contain at least one task.")
    if len(raw_tasks) > MAX_TASKS_PER_PLAN:
        raise InvalidPlanError(f"Plan cannot contain more than {MAX_TASKS_PER_PLAN} tasks.")

    tasks: list[TaskState] = []
    seen_ids: set[str] = set()
    expectation_characters = 0
    for raw_task in raw_tasks:
        if not isinstance(raw_task, dict):
            raise InvalidPlanError("Each plan task must be an object.")
        if set(raw_task) != {
            "task_id",
            "description",
            "dependencies",
            "expected_outputs",
        }:
            raise InvalidPlanError("Each task must contain only declared task fields.")
        task_id = raw_task.get("task_id")
        description = raw_task.get("description")
        dependencies = raw_task.get("dependencies")
        expected_outputs = raw_task.get("expected_outputs")
        if not isinstance(task_id, str) or not task_id.strip():
            raise InvalidPlanError("Each task must have a non-empty task_id.")
        task_id = task_id.strip()
        if len(task_id) > 64:
            raise InvalidPlanError("Task IDs cannot exceed 64 characters.")
        if task_id in seen_ids:
            raise InvalidPlanError(f"Duplicate task ID: {task_id}")
        if not isinstance(description, str) or not description.strip():
            raise InvalidPlanError(f"Task {task_id} must have a description.")
        description = description.strip()
        if len(description) > 2_000:
            raise InvalidPlanError(f"Task {task_id} description is too long.")
        if not isinstance(dependencies, list) or any(
            not isinstance(dependency, str) or not dependency.strip()
            for dependency in dependencies
        ):
            raise InvalidPlanError(f"Task {task_id} dependencies must be a list of IDs.")
        dependencies = [dependency.strip() for dependency in dependencies]
        if len(dependencies) > MAX_TASKS_PER_PLAN - 1:
            raise InvalidPlanError(f"Task {task_id} has too many dependencies.")
        if len(set(dependencies)) != len(dependencies):
            raise InvalidPlanError(f"Task {task_id} has duplicate dependencies.")
        if (
            not isinstance(expected_outputs, list)
            or len(expected_outputs) > MAX_EXPECTED_OUTPUTS_PER_TASK
        ):
            raise InvalidPlanError(
                f"Task {task_id} expected_outputs must be a list of at most "
                f"{MAX_EXPECTED_OUTPUTS_PER_TASK} items."
            )
        validated_outputs: list[ExpectedOutput] = []
        seen_paths: set[str] = set()
        for item in expected_outputs:
            if not isinstance(item, dict) or set(item) not in (
                {"path", "criteria"},
                {"path", "criteria", "exact_content"},
            ):
                raise InvalidPlanError(f"Task {task_id} has a malformed expected output.")
            path = item.get("path")
            criteria = item.get("criteria")
            if not isinstance(path, str):
                raise InvalidPlanError(f"Task {task_id} has an invalid expected output path.")
            try:
                normalized_path = normalize_workspace_relative_path(path)
            except (TypeError, ValueError) as error:
                raise InvalidPlanError(
                    f"Task {task_id} has an invalid expected output path."
                ) from error
            if normalized_path in seen_paths:
                raise InvalidPlanError(f"Task {task_id} repeats an expected output path.")
            if (
                not isinstance(criteria, list)
                or len(criteria) > MAX_CRITERIA_PER_OUTPUT
                or any(
                    not isinstance(criterion, str)
                    or not criterion.strip()
                    or len(criterion) > 2_000
                    for criterion in criteria
                )
            ):
                raise InvalidPlanError(
                    f"Task {task_id} expected output criteria must be non-empty strings."
                )
            exact_content = item.get("exact_content")
            if exact_content is not None and not isinstance(exact_content, str):
                raise InvalidPlanError(f"Task {task_id} exact_content must be a string.")
            if exact_content == "":
                raise InvalidPlanError(
                    f"Task {task_id} exact_content cannot be empty."
                )
            if not criteria and exact_content is None:
                raise InvalidPlanError(
                    f"Task {task_id} expected output requires content criteria."
                )
            if (
                exact_content is not None
                and len(exact_content) > MAX_EXACT_CONTENT_LENGTH
            ):
                raise InvalidPlanError(f"Task {task_id} exact_content is too long.")
            expectation_characters += len(normalized_path)
            expectation_characters += sum(len(criterion) for criterion in criteria)
            expectation_characters += len(exact_content or "")
            if expectation_characters > MAX_EXPECTATION_CHARS_PER_PLAN:
                raise InvalidPlanError("Plan verification criteria are too large.")
            seen_paths.add(normalized_path)
            validated_outputs.append(
                ExpectedOutput(normalized_path, list(criteria), exact_content)
            )
        seen_ids.add(task_id)
        tasks.append(
            TaskState(
                task_id=task_id,
                description=description,
                dependencies=list(dependencies),
                expected_outputs=validated_outputs,
            )
        )

    task_ids = {task.task_id for task in tasks}
    for task in tasks:
        for dependency in task.dependencies:
            if dependency not in task_ids:
                raise InvalidPlanError(
                    f"Task {task.task_id} depends on unknown task {dependency}."
                )
            if dependency == task.task_id:
                raise InvalidPlanError(f"Task {task.task_id} cannot depend on itself.")

    _validate_acyclic(tasks)
    return tasks


def validate_acceptance_contract(
    raw_contract: Any,
) -> dict[str, list[ExpectedOutput]]:
    """Validate caller-supplied output criteria independently of the plan."""
    if raw_contract is None or raw_contract == {}:
        return {}
    if not isinstance(raw_contract, dict) or len(raw_contract) > MAX_TASKS_PER_PLAN:
        raise InvalidPlanError("Acceptance contract must map task IDs to expected outputs.")

    raw_tasks: list[dict[str, Any]] = []
    for task_id, outputs in raw_contract.items():
        if not isinstance(outputs, list) or not outputs:
            raise InvalidPlanError("Each acceptance contract task needs expected outputs.")
        serialized_outputs = []
        for output in outputs:
            if not isinstance(output, ExpectedOutput):
                raise InvalidPlanError("Acceptance contract outputs are malformed.")
            serialized_outputs.append(
                {
                    "path": output.path,
                    "criteria": output.criteria,
                    **(
                        {"exact_content": output.exact_content}
                        if output.exact_content is not None
                        else {}
                    ),
                }
            )
        raw_tasks.append(
            {
                "task_id": task_id,
                "description": "Caller-supplied acceptance contract",
                "dependencies": [],
                "expected_outputs": serialized_outputs,
            }
        )

    validated = validate_plan(raw_tasks)
    return {task.task_id: task.expected_outputs for task in validated}


def _validate_acyclic(tasks: list[TaskState]) -> None:
    dependencies = {task.task_id: task.dependencies for task in tasks}
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(task_id: str) -> None:
        if task_id in visiting:
            raise InvalidPlanError("Plan contains a circular dependency.")
        if task_id in visited:
            return
        visiting.add(task_id)
        for dependency in dependencies[task_id]:
            visit(dependency)
        visiting.remove(task_id)
        visited.add(task_id)

    for task in tasks:
        visit(task.task_id)


def generate_plan(
    objective: str,
    *,
    acceptance_contract: dict[str, list[ExpectedOutput]] | None = None,
) -> list[TaskState]:
    """Ask Gemini for a structured task list, then validate it locally."""
    contract = validate_acceptance_contract(acceptance_contract)
    contract_instruction = ""
    if contract:
        contract_instruction = (
            " The caller supplied an independent acceptance contract. Include each "
            "contract task ID exactly and produce its specified output path. The "
            "contract, not your expected_outputs declarations, controls acceptance: "
            + json.dumps(
                {
                    task_id: [
                        {
                            "path": output.path,
                            "criteria": output.criteria,
                            **(
                                {"exact_content": output.exact_content}
                                if output.exact_content is not None
                                else {}
                            ),
                        }
                        for output in outputs
                    ]
                    for task_id, outputs in contract.items()
                }
            )
        )
    response = client.models.generate_content(
        model=model,
        contents=(
            "Break this objective into a short plan of executable tasks. Use stable "
            "unique task IDs and list prerequisite IDs in dependencies. For each task, "
            "include expected_outputs: an empty array if it has no file result, or "
            "workspace-relative artifact paths with literal required content criteria. "
            "Use exact_content when the entire file should match exactly. Do not make "
            "criteria vague or claim success for a task without file results. "
            f"Do not include shell commands.{contract_instruction} Objective: {objective}"
        ),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_PLAN_SCHEMA,
        ),
    )
    try:
        payload = json.loads(response.text or "")
    except json.JSONDecodeError as error:
        raise InvalidPlanError("Gemini returned an invalid plan format.") from error
    if not isinstance(payload, dict) or set(payload) != {"tasks"}:
        raise InvalidPlanError("Plan response must contain only a tasks field.")
    tasks = validate_plan(payload["tasks"])
    missing_contract_tasks = set(contract) - {task.task_id for task in tasks}
    if missing_contract_tasks:
        raise InvalidPlanError(
            "Generated plan omitted task IDs required by the acceptance contract."
        )
    return tasks
