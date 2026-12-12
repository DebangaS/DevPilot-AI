"""Gemini function declarations and the filesystem tool dispatcher."""

from collections.abc import Callable
from typing import Any

from google.genai import types

from app.tools.filesystem import list_files, read_file, write_file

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


def execute_tool(name: str, arguments: Any) -> Any:
    """Validate and execute one declared tool, returning errors as data."""
    function = _TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"error": f"Unknown tool: {name}"}
    if not isinstance(arguments, dict):
        return {"error": "Tool arguments must be an object."}

    required = _REQUIRED_ARGUMENTS[name]
    allowed = _ALLOWED_ARGUMENTS[name]
    missing = required - arguments.keys()
    unexpected = arguments.keys() - allowed
    if missing:
        return {"error": f"Missing required arguments: {', '.join(sorted(missing))}"}
    if unexpected:
        return {"error": f"Unexpected arguments: {', '.join(sorted(unexpected))}"}
    if any(not isinstance(value, str) for value in arguments.values()):
        return {"error": "Tool arguments must have string values."}

    try:
        return function(**arguments)
    except (OSError, ValueError, TypeError) as error:
        return {"error": str(error)}
