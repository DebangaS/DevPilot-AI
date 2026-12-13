"""Typed results from filesystem tool dispatch."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class ToolOutcomeKind(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SECURITY_DENIED = "security_denied"


@dataclass(frozen=True)
class ToolExecutionOutcome:
    kind: ToolOutcomeKind
    result: Any
    normalized_path: str | None = None
