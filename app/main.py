
import logging
import sqlite3
from dataclasses import asdict
from ipaddress import ip_address
from typing import Self

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from google.genai.errors import APIError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.agent import history as task_history
from app.agent.agent import ask_agent
from app.agent.execution import run_autonomous
from app.agent.models import ExpectedOutput, TaskStatus
from app.agent.planning import InvalidPlanError
from app.agent.redaction import redact_value

app = FastAPI(title="DevPilot AI")
logger = logging.getLogger(__name__)


@app.middleware("http")
async def require_local_client(request: Request, call_next):
    """Reject requests that did not originate from a loopback client."""
    client = request.client
    try:
        is_loopback = client is not None and ip_address(client.host).is_loopback
    except ValueError:
        is_loopback = False
    if not is_loopback:
        return JSONResponse(status_code=403, content={"detail": "Local access only."})
    return await call_next(request)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str


class AcceptanceOutputRequest(BaseModel):
    path: str = Field(min_length=1, max_length=1_024)
    criteria: list[str] = Field(default_factory=list, max_length=10)
    exact_content: str | None = Field(default=None, max_length=50_000)

    @field_validator("criteria")
    @classmethod
    def validate_criteria(cls, value: list[str]) -> list[str]:
        if any(not item.strip() or len(item) > 2_000 for item in value):
            raise ValueError("Acceptance criteria must be non-empty and within size limits.")
        return value

    @model_validator(mode="after")
    def require_criteria(self) -> Self:
        if not self.criteria and self.exact_content is None:
            raise ValueError("Acceptance output requires criteria or exact_content.")
        if self.exact_content == "":
            raise ValueError("exact_content cannot be empty.")
        return self


class AutonomousRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str = Field(min_length=1, max_length=10_000)
    acceptance_contract: dict[str, list[AcceptanceOutputRequest]] | None = Field(
        default=None, max_length=20
    )

    @field_validator("objective")
    @classmethod
    def objective_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Objective cannot be blank.")
        return value.strip()


@app.get("/")
def home():
    return {"message": "DevPilot AI is running"}


@app.post("/chat")
def chat(request: ChatRequest):
    try:
        response = ask_agent(request.message)
        return {"response": response}
    except APIError as error:
        raise HTTPException(
            status_code=500,
            detail="AI request failed. Check server logs."
        ) from error


@app.post("/autonomous")
def autonomous(request: AutonomousRequest):
    try:
        report = run_autonomous(
            request.objective,
            authorized_overwrites=frozenset(),
            acceptance_contract=(
                {
                    task_id: [
                        ExpectedOutput(item.path, item.criteria, item.exact_content)
                        for item in outputs
                    ]
                    for task_id, outputs in (request.acceptance_contract or {}).items()
                }
                or None
            ),
        )
    except InvalidPlanError as error:
        raise HTTPException(
            status_code=422,
            detail="The generated plan was invalid and was not executed.",
        ) from error
    except APIError as error:
        raise HTTPException(
            status_code=502,
            detail="Autonomous execution failed because the AI service was unavailable.",
        ) from error

    response = asdict(report)
    for task in response["tasks"]:
        if (
            task["status"] is TaskStatus.SUCCEEDED
            and task["acceptance_status"] is not TaskStatus.SUCCEEDED
        ):
            task["status"] = TaskStatus.UNVERIFIED
    if any(
        task["status"] in {TaskStatus.FAILED, TaskStatus.SKIPPED, TaskStatus.PARTIAL}
        for task in response["tasks"]
    ):
        has_completed_work = any(
            task["status"]
            in {TaskStatus.SUCCEEDED, TaskStatus.UNVERIFIED, TaskStatus.PARTIAL}
            for task in response["tasks"]
        )
        response["status"] = (
            TaskStatus.PARTIAL if has_completed_work else TaskStatus.FAILED
        )
    elif any(
        task["status"] is TaskStatus.UNVERIFIED for task in response["tasks"]
    ):
        response["status"] = TaskStatus.UNVERIFIED
    sanitized_response = redact_value(response)
    try:
        task_history.save_run(
            sanitized_response["objective"],
            str(sanitized_response["status"]),
            sanitized_response,
        )
    except (OSError, sqlite3.Error):
        warning = "Autonomous execution completed, but the run could not be saved to history."
        logger.warning(warning)
        sanitized_response["persistence_warning"] = warning
    return sanitized_response


@app.get("/history")
def get_history(limit: int = Query(default=20, ge=1, le=100)):
    try:
        return {"runs": task_history.list_runs(limit)}
    except (OSError, sqlite3.Error):
        raise HTTPException(
            status_code=500, detail="Task history is temporarily unavailable."
        ) from None
