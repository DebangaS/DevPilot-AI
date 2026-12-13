
import hashlib
import os
import re
from pathlib import Path, PureWindowsPath

from app.tools.secure_io import (
    SECURE_WORKSPACE_IO,
    UnsafeWorkspacePathError,
)

# Keep the configured root lexical so secure_io can detect a root symlink or
# reparse point instead of silently adopting its destination as the workspace.
WORKSPACE = Path("workspace").absolute()

_WINDOWS_RESERVED_NAMES = re.compile(
    r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?$", re.IGNORECASE
)


class WorkspaceSecurityError(ValueError):
    """Raised when a filesystem path escapes the configured workspace."""


class WorkspaceFileNotFoundError(ValueError):
    """Raised when a normalized workspace file does not exist."""


def normalize_workspace_relative_path(path: str, *, allow_root: bool = False) -> str:
    """Validate and normalize a path without resolving symlinks or accessing disk."""
    if not isinstance(path, str) or not path or "\x00" in path:
        raise WorkspaceSecurityError("Workspace path must be a non-empty relative path.")
    if allow_root and path == ".":
        return "."
    windows_path = PureWindowsPath(path)
    normalized = path.replace("\\", "/")
    if windows_path.drive or windows_path.root or normalized.startswith("/"):
        raise WorkspaceSecurityError("Workspace path must be relative.")
    parts = normalized.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise WorkspaceSecurityError("Workspace path contains an invalid component.")
    for part in parts:
        if (
            any(ord(char) < 32 for char in part)
            or any(char in '<>:"|?*' for char in part)
            or part.endswith((".", " "))
            or _WINDOWS_RESERVED_NAMES.fullmatch(part)
            or len(part.encode("utf-16-le")) // 2 > 255
        ):
            raise WorkspaceSecurityError("Workspace path contains an invalid component.")
    return "/".join(parts)


def safe_path(path: str) -> Path:
    normalized = normalize_workspace_relative_path(path, allow_root=True)
    root = Path(os.path.abspath(WORKSPACE))
    if normalized == ".":
        return root
    target = root / Path(*normalized.split("/"))

    if not target.is_relative_to(root):
        raise WorkspaceSecurityError("Access outside workspace is prohibited")

    return target


def list_files(path: str = ".") -> list[str]:
    normalized = normalize_workspace_relative_path(path, allow_root=True)
    try:
        return SECURE_WORKSPACE_IO.list_files(WORKSPACE, normalized)
    except FileNotFoundError as error:
        raise ValueError("Directory not found") from error
    except UnsafeWorkspacePathError as error:
        raise WorkspaceSecurityError(str(error)) from error


def read_file(path: str) -> str:
    normalized = normalize_workspace_relative_path(path)
    try:
        return SECURE_WORKSPACE_IO.read_file(WORKSPACE, normalized)
    except FileNotFoundError as error:
        raise WorkspaceFileNotFoundError("File not found") from error
    except UnsafeWorkspacePathError as error:
        raise WorkspaceSecurityError(str(error)) from error


def snapshot_file(path: str) -> str | None:
    """Return a content digest through secure I/O, or None if the file is absent."""
    normalized = normalize_workspace_relative_path(path)
    try:
        content = SECURE_WORKSPACE_IO.read_file(WORKSPACE, normalized)
    except FileNotFoundError:
        return None
    except UnsafeWorkspacePathError as error:
        raise WorkspaceSecurityError(str(error)) from error
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def write_file(path: str, content: str, *, allow_overwrite: bool = False) -> str:
    normalized = normalize_workspace_relative_path(path)
    try:
        SECURE_WORKSPACE_IO.write_file(
            WORKSPACE,
            normalized,
            content,
            allow_overwrite=allow_overwrite,
        )
    except UnsafeWorkspacePathError as error:
        raise WorkspaceSecurityError(str(error)) from error

    return f"File saved: {path}"
