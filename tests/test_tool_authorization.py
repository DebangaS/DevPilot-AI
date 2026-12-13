import os
import subprocess
from pathlib import Path

import pytest

from app.tools import filesystem, registry, secure_io
from app.tools.outcomes import ToolOutcomeKind


def _use_workspace(monkeypatch, workspace: Path) -> None:
    monkeypatch.setattr(filesystem, "WORKSPACE", workspace)
    monkeypatch.setattr(registry, "WORKSPACE", workspace)


def test_existing_file_overwrite_requires_exact_authorization(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("original", encoding="utf-8")
    _use_workspace(monkeypatch, workspace)

    denied = registry.execute_tool(
        "write_file",
        {"path": "notes.txt", "content": "changed"},
    )

    assert "authorization" in denied["error"]
    assert (workspace / "notes.txt").read_text(encoding="utf-8") == "original"

    authorized = registry.normalize_authorized_overwrites(["notes.txt"])
    saved = registry.execute_tool(
        "write_file",
        {"path": "notes.txt", "content": "changed"},
        authorized_overwrites=authorized,
    )

    assert saved == "File saved: notes.txt"
    assert (workspace / "notes.txt").read_text(encoding="utf-8") == "changed"


def test_unauthorized_overwrite_has_typed_security_outcome(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("original", encoding="utf-8")
    _use_workspace(monkeypatch, workspace)

    outcome = registry.execute_tool_with_outcome(
        "write_file", {"path": "notes.txt", "content": "changed"}
    )

    assert outcome.kind is ToolOutcomeKind.SECURITY_DENIED
    assert "authorization" in outcome.result["error"]
    assert (workspace / "notes.txt").read_text(encoding="utf-8") == "original"


def test_new_file_does_not_require_overwrite_authorization(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _use_workspace(monkeypatch, workspace)

    result = registry.execute_tool(
        "write_file",
        {"path": "new.txt", "content": "new"},
        authorized_overwrites=set(),
    )

    assert result == "File saved: new.txt"
    assert (workspace / "new.txt").read_text(encoding="utf-8") == "new"


@pytest.mark.parametrize("path", ["", "../outside.txt", "sub/../notes.txt"])
def test_overwrite_grants_reject_non_exact_or_unsafe_paths(path):
    with pytest.raises(ValueError):
        registry.normalize_authorized_overwrites([path])


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", "C:\\Windows\\win.ini"])
def test_traversal_and_absolute_paths_have_typed_security_denials(
    monkeypatch, tmp_path, path
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _use_workspace(monkeypatch, workspace)

    outcome = registry.execute_tool_with_outcome("read_file", {"path": path})

    assert outcome.kind is ToolOutcomeKind.SECURITY_DENIED
    assert "security policy" in outcome.result["error"]


def _symlink_or_skip(link: Path, target: Path, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as error:
        pytest.skip(f"The Windows test account cannot create symlinks: {error}")


def _create_junction_or_skip(junction: Path, target: Path) -> None:
    if os.name != "nt":
        pytest.skip("Requires native Windows junction support.")
    result = subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/J", str(junction), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.skip(
            "The temporary filesystem does not support junction creation: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    assert junction.is_junction(), "mklink did not create a Windows junction"


def test_symlink_grant_does_not_authorize_target_name(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "target.txt"
    target.write_text("original", encoding="utf-8")
    _symlink_or_skip(workspace / "alias.txt", target)
    _use_workspace(monkeypatch, workspace)

    with pytest.raises(ValueError):
        registry.normalize_authorized_overwrites(["alias.txt"])

    result = registry.execute_tool(
        "write_file",
        {"path": "target.txt", "content": "changed"},
        authorized_overwrites={"alias.txt"},
    )

    assert "authorization" in result["error"]
    typed_result = registry.execute_tool_with_outcome(
        "read_file", {"path": "alias.txt"}
    )
    assert typed_result.kind is ToolOutcomeKind.SECURITY_DENIED
    assert target.read_text(encoding="utf-8") == "original"


def test_symlink_to_outside_workspace_is_rejected(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside.txt"
    workspace.mkdir()
    outside.write_text("outside", encoding="utf-8")
    _symlink_or_skip(workspace / "outside-link.txt", outside)
    _use_workspace(monkeypatch, workspace)

    with pytest.raises(ValueError):
        registry.normalize_authorized_overwrites(["outside-link.txt"])
    with pytest.raises(filesystem.WorkspaceSecurityError):
        filesystem.read_file("outside-link.txt")


def test_configured_workspace_symlink_is_not_adopted_as_root(monkeypatch, tmp_path):
    actual_workspace = tmp_path / "actual-workspace"
    configured_workspace = tmp_path / "workspace-link"
    actual_workspace.mkdir()
    (actual_workspace / "secret.txt").write_text("outside root", encoding="utf-8")
    _symlink_or_skip(configured_workspace, actual_workspace, target_is_directory=True)
    _use_workspace(monkeypatch, configured_workspace)

    with pytest.raises(ValueError):
        registry.normalize_authorized_overwrites(["secret.txt"])
    with pytest.raises(filesystem.WorkspaceSecurityError):
        filesystem.read_file("secret.txt")


def test_reparse_directory_component_is_rejected_for_overwrite_grant(
    monkeypatch, tmp_path
):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    _symlink_or_skip(workspace / "redirect", outside, target_is_directory=True)
    _use_workspace(monkeypatch, workspace)

    with pytest.raises(ValueError):
        registry.normalize_authorized_overwrites(["redirect/new.txt"])


def test_reparse_read_denial_has_typed_security_outcome(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _use_workspace(monkeypatch, workspace)

    class ReparsePointIO:
        def read_file(self, _root, _path):
            raise secure_io.UnsafeWorkspacePathError("reparse point")

    monkeypatch.setattr(filesystem, "SECURE_WORKSPACE_IO", ReparsePointIO())
    outcome = registry.execute_tool_with_outcome(
        "read_file", {"path": "redirect/secret.txt"}
    )

    assert outcome.kind is ToolOutcomeKind.SECURITY_DENIED
    assert "security policy" in outcome.result["error"]


def test_symlink_substitution_before_handle_open_fails_closed(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    _use_workspace(monkeypatch, workspace)
    grants = registry.normalize_authorized_overwrites(["redirect/new.txt"])
    secure_io = filesystem.SECURE_WORKSPACE_IO

    class SubstituteSymlink:
        def validate_path(self, root, path):
            return secure_io.validate_path(root, path)

        def write_file(self, root, path, content, allow_overwrite):
            _symlink_or_skip(workspace / "redirect", outside, target_is_directory=True)
            return secure_io.write_file(root, path, content, allow_overwrite)

        def read_file(self, root, path):
            return secure_io.read_file(root, path)

        def list_files(self, root, path):
            return secure_io.list_files(root, path)

    monkeypatch.setattr(filesystem, "SECURE_WORKSPACE_IO", SubstituteSymlink())
    result = registry.execute_tool(
        "write_file",
        {"path": "redirect/new.txt", "content": "must not escape"},
        authorized_overwrites=grants,
    )

    assert "error" in result
    assert not (outside / "new.txt").exists()


def test_injected_reparse_substitution_is_blocked_before_write(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    _use_workspace(monkeypatch, workspace)
    grants = registry.normalize_authorized_overwrites(["redirect/new.txt"])

    if os.name == "nt":
        original_open = secure_io._windows_open_directory

        def open_directory(parent, name, create, *, grant_child_creation=False):
            if name == "redirect":
                raise secure_io.UnsafeWorkspacePathError(
                    "Workspace directory contains a reparse point."
                )
            return original_open(
                parent,
                name,
                create,
                grant_child_creation=grant_child_creation,
            )

        monkeypatch.setattr(secure_io, "_windows_open_directory", open_directory)
    else:
        original_walk = secure_io._posix_walk_directories

        def walk_directories(root, components, *, create):
            if "redirect" in components:
                raise secure_io.UnsafeWorkspacePathError(
                    "Workspace path contains a substituted symlink."
                )
            return original_walk(root, components, create=create)

        monkeypatch.setattr(secure_io, "_posix_walk_directories", walk_directories)

    result = registry.execute_tool(
        "write_file",
        {"path": "redirect/new.txt", "content": "must not escape"},
        authorized_overwrites=grants,
    )

    assert "error" in result
    assert not (outside / "new.txt").exists()
    assert not (workspace / "redirect" / "new.txt").exists()


def test_native_junction_is_denied_by_read_and_overwrite_tools(
    monkeypatch, tmp_path
):
    if os.name != "nt":
        pytest.skip("Requires native Windows junction support.")
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("outside", encoding="utf-8")
    _create_junction_or_skip(workspace / "redirect", outside)
    _use_workspace(monkeypatch, workspace)

    read_result = registry.execute_tool_with_outcome(
        "read_file", {"path": "redirect/secret.txt"}
    )
    with pytest.raises(ValueError):
        registry.normalize_authorized_overwrites(["redirect/new.txt"])
    write_result = registry.execute_tool_with_outcome(
        "write_file",
        {"path": "redirect/new.txt", "content": "blocked"},
        authorized_overwrites={"redirect/new.txt"},
    )

    assert read_result.kind is ToolOutcomeKind.SECURITY_DENIED
    assert write_result.kind is ToolOutcomeKind.SECURITY_DENIED
    assert not (outside / "new.txt").exists()
    assert (outside / "secret.txt").read_text(encoding="utf-8") == "outside"


def test_native_hard_link_cannot_be_read_or_overwritten(monkeypatch, tmp_path):
    if os.name != "nt":
        pytest.skip("Requires native Windows hard-link behavior.")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    original = workspace / "original.txt"
    original.write_text("preserve", encoding="utf-8")
    linked = workspace / "linked.txt"
    try:
        os.link(original, linked)
    except OSError as error:
        pytest.skip(f"The temporary filesystem cannot create hard links: {error}")
    _use_workspace(monkeypatch, workspace)

    read_result = registry.execute_tool_with_outcome(
        "read_file", {"path": "linked.txt"}
    )
    with pytest.raises(ValueError):
        registry.normalize_authorized_overwrites(["linked.txt"])
    write_result = registry.execute_tool_with_outcome(
        "write_file",
        {"path": "linked.txt", "content": "changed"},
        authorized_overwrites={"linked.txt"},
    )

    assert read_result.kind is ToolOutcomeKind.SECURITY_DENIED
    assert write_result.kind is ToolOutcomeKind.SECURITY_DENIED
    assert original.read_text(encoding="utf-8") == "preserve"
    assert linked.read_text(encoding="utf-8") == "preserve"


def test_native_tool_write_blocks_directory_rename_while_handle_is_held(
    monkeypatch, tmp_path
):
    if os.name != "nt":
        pytest.skip("Requires native Windows directory handle sharing semantics.")
    workspace = tmp_path / "workspace"
    nested = workspace / "nested"
    moved = workspace / "moved"
    workspace.mkdir()
    nested.mkdir()
    (tmp_path / "outside").mkdir()
    _use_workspace(monkeypatch, workspace)
    original_open = secure_io._windows_open_relative
    attempts: list[tuple[str, int | None]] = []

    def attempt_substitution(api, parent, name, **kwargs):
        if name == "result.txt" and kwargs.get("directory") is False:
            try:
                os.rename(nested, moved)
            except OSError as error:
                attempts.append(("blocked", getattr(error, "winerror", None)))
            else:
                attempts.append(("renamed", None))
        return original_open(api, parent, name, **kwargs)

    monkeypatch.setattr(secure_io, "_windows_open_relative", attempt_substitution)
    result = registry.execute_tool_with_outcome(
        "write_file", {"path": "nested/result.txt", "content": "inside"}
    )

    assert len(attempts) == 1
    if attempts[0][0] == "blocked" and attempts[0][1] != 32:
        pytest.skip(
            "The filesystem did not report a Windows sharing violation for "
            f"the held directory handle: winerror={attempts[0][1]}"
        )
    assert attempts == [("blocked", 32)]
    assert result.kind is ToolOutcomeKind.SUCCEEDED
    assert (nested / "result.txt").read_text(encoding="utf-8") == "inside"
    assert not (moved / "result.txt").exists()
