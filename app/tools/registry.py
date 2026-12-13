"""Gemini function declarations and the filesystem tool dispatcher."""

from collections.abc import Callable
from collections.abc import Set as AbstractSet
from typing import Any

from google.genai import types

from app.tools.filesystem import (
    WORKSPACE,
    WorkspaceSecurityError,
    list_files,
    normalize_workspace_relative_path,
    read_file,
    write_file,
)
from app.tools.outcomes import ToolExecutionOutcome, ToolOutcomeKind
from app.tools.secure_io import SECURE_WORKSPACE_IO, OverwriteAuthorizationError
from app.tools.sensitive import is_sensitive_path

TOOL_DECLARATIONS = [
    types.FunctionDeclaration(
        name="list_files",
        description="List files and directories in the workspace.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "path": types.Schema(
                    type=types.Type.STRING,
                    description="Workspace-relative directory path. Defaults to '.'.",
                )
            },
        ),
    ),
    types.FunctionDeclaration(
        name="read_file",
        description="Read a UTF-8 text file in the workspace.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "path": types.Schema(
                    type=types.Type.STRING,
                    description="Workspace-relative file path.",
                )
            },
            required=["path"],
        ),
    ),
    types.FunctionDeclaration(
        name="write_file",
        description="Write UTF-8 text to a file in the workspace.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "path": types.Schema(
                    type=types.Type.STRING,
                    description="Workspace-relative file path.",
                ),
                "content": types.Schema(
                    type=types.Type.STRING,
                    description="Text to write to the file.",
                ),
            },
            required=["path", "content"],
        ),
    ),
]


_TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "list_files": list_files,
    "read_file": read_file,
    "write_file": write_file,
}
_REQUIRED_ARGUMENTS = {
    "list_files": set(),
    "read_file": {"path"},
    "write_file": {"path", "content"},
}
_ALLOWED_ARGUMENTS = {
    "list_files": {"path"},
    "read_file": {"path"},
    "write_file": {"path", "content"},
}


def normalize_authorized_overwrites(paths: list[str]) -> set[str]:
    """Validate exact workspace-relative paths approved for overwriting."""
    authorized: set[str] = set()
    for path in paths:
        normalized = normalize_workspace_relative_path(path)
        SECURE_WORKSPACE_IO.validate_path(WORKSPACE, normalized)
        authorized.add(normalized)
    return authorized


def execute_tool(
    name: str,
    arguments: Any,
    *,
    authorized_overwrites: AbstractSet[str] = frozenset(),
) -> Any:
    """Compatibility wrapper returning only the tool's result value."""
    return execute_tool_with_outcome(
        name,
        arguments,
        authorized_overwrites=authorized_overwrites,
    ).result


def execute_tool_with_outcome(
    name: str,
    arguments: Any,
    *,
    authorized_overwrites: AbstractSet[str] = frozenset(),
) -> ToolExecutionOutcome:
    """Validate and execute one tool with a typed, safe outcome."""
    function = _TOOL_FUNCTIONS.get(name)
    if function is None:
        return ToolExecutionOutcome(
            ToolOutcomeKind.FAILED, {"error": f"Unknown tool: {name}"}
        )
    if not isinstance(arguments, dict):
        return ToolExecutionOutcome(
            ToolOutcomeKind.FAILED, {"error": "Tool arguments must be an object."}
        )

    required = _REQUIRED_ARGUMENTS[name]
    allowed = _ALLOWED_ARGUMENTS[name]
    missing = required - arguments.keys()
    unexpected = arguments.keys() - allowed
    if missing:
        return ToolExecutionOutcome(
            ToolOutcomeKind.FAILED,
            {"error": f"Missing required arguments: {', '.join(sorted(missing))}"},
        )
    if unexpected:
        return ToolExecutionOutcome(
            ToolOutcomeKind.FAILED,
            {"error": f"Unexpected arguments: {', '.join(sorted(unexpected))}"},
        )
    if any(not isinstance(value, str) for value in arguments.values()):
        return ToolExecutionOutcome(
            ToolOutcomeKind.FAILED,
            {"error": "Tool arguments must have string values."},
        )

    normalized_path: str | None = None
    call_arguments = dict(arguments)
    if "path" in arguments:
        try:
            normalized_path = normalize_workspace_relative_path(
                arguments["path"], allow_root=name == "list_files"
            )
        except WorkspaceSecurityError:
            return ToolExecutionOutcome(
                ToolOutcomeKind.SECURITY_DENIED,
                {"error": "Workspace security policy denied this path."},
            )
        call_arguments["path"] = normalized_path

    if name == "read_file" and normalized_path and is_sensitive_path(normalized_path):
        return ToolExecutionOutcome(
            ToolOutcomeKind.SECURITY_DENIED,
            {"error": "Reading this credential-bearing file is blocked."},
            normalized_path,
        )

    try:
        if name == "write_file":
            assert normalized_path is not None
            result = write_file(
                normalized_path,
                call_arguments["content"],
                allow_overwrite=normalized_path in authorized_overwrites,
            )
        else:
            result = function(**call_arguments)
        return ToolExecutionOutcome(
            ToolOutcomeKind.SUCCEEDED, result, normalized_path
        )
    except OverwriteAuthorizationError:
        return ToolExecutionOutcome(
            ToolOutcomeKind.SECURITY_DENIED,
            {"error": "Overwriting requires explicit authorization for this exact path."},
            normalized_path,
        )
    except WorkspaceSecurityError:
        return ToolExecutionOutcome(
            ToolOutcomeKind.SECURITY_DENIED,
            {"error": "Workspace security policy denied this operation."},
            normalized_path,
        )
    except (OSError, ValueError, TypeError) as error:
        return ToolExecutionOutcome(
            ToolOutcomeKind.FAILED, {"error": str(error)}, normalized_path
        )
    except Exception:  # noqa: BLE001 - contain unexpected tool errors at the boundary.
        return ToolExecutionOutcome(
            ToolOutcomeKind.FAILED,
            {"error": "Tool execution failed safely."},
            normalized_path,
        )
