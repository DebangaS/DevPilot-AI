"""SQLite persistence for completed autonomous runs."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.agent.redaction import redact_text, redact_value
from app.tools.secure_io import UnsafeWorkspacePathError, hold_regular_file

HISTORY_DB_PATH = Path(__file__).resolve().parents[2] / ".devpilot" / "task_history.sqlite3"
_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS task_history (
    run_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    objective TEXT NOT NULL,
    status TEXT NOT NULL,
    report_json TEXT NOT NULL
)
"""


@contextmanager
def _connection(*, writable: bool) -> Iterator[sqlite3.Connection]:
    root = HISTORY_DB_PATH.parent.parent
    relative_path = f"{HISTORY_DB_PATH.parent.name}/{HISTORY_DB_PATH.name}"
    try:
        with hold_regular_file(root, relative_path, create=writable):
            if writable:
                connection = sqlite3.connect(HISTORY_DB_PATH, timeout=10)
            else:
                connection = sqlite3.connect(
                    f"{HISTORY_DB_PATH.as_uri()}?mode=ro",
                    uri=True,
                    timeout=10,
                )
            try:
                yield connection
            finally:
                connection.close()
    except UnsafeWorkspacePathError:
        raise sqlite3.OperationalError(
            "Task history path failed filesystem security validation."
        ) from None


def save_run(objective: str, status: str, report: dict[str, Any]) -> dict[str, Any]:
    """Persist a sanitized completed report and return its history record."""
    run_id = str(uuid4())
    timestamp = datetime.now(UTC).isoformat()
    safe_objective = redact_text(objective)
    safe_report = redact_value(report)
    report_json = json.dumps(safe_report, ensure_ascii=False)
    safe_status = redact_text(str(status))

    with _connection(writable=True) as connection, connection:
        connection.execute(_CREATE_TABLE)
        connection.execute(
            "INSERT INTO task_history "
            "(run_id, timestamp, objective, status, report_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (run_id, timestamp, safe_objective, safe_status, report_json),
        )
    return {
        "run_id": run_id,
        "timestamp": timestamp,
        "objective": safe_objective,
        "status": safe_status,
        "report": safe_report,
    }


def list_runs(limit: int = 20) -> list[dict[str, Any]]:
    """Return recent task history, with a bounded result count."""
    if not 1 <= limit <= 100:
        raise ValueError("History limit must be between 1 and 100.")

    try:
        with _connection(writable=False) as connection:
            rows = connection.execute(
                "SELECT run_id, timestamp, objective, status, report_json "
                "FROM task_history ORDER BY timestamp DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
    except FileNotFoundError:
        return []
    except sqlite3.OperationalError as error:
        if "no such table" in str(error).lower():
            return []
        raise

    return [
        {
            "run_id": run_id,
            "timestamp": timestamp,
            "objective": objective,
            "status": status,
            "report": json.loads(report_json),
        }
        for run_id, timestamp, objective, status, report_json in rows
    ]
