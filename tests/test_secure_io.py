import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.tools import secure_io


def _require_windows() -> None:
    if os.name != "nt":
        pytest.skip("Requires native Windows filesystem handles.")


def _create_junction_or_skip(junction: Path, target: Path) -> None:
    _require_windows()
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


def test_opened_reparse_component_is_rejected_and_handle_closed(monkeypatch):
    api = object()
    handle = object()
    monkeypatch.setattr(secure_io, "_windows_api", lambda: api)
    monkeypatch.setattr(secure_io, "_windows_open_relative", Mock(return_value=handle))
    monkeypatch.setattr(
        secure_io,
        "_windows_file_info",
        Mock(return_value=SimpleNamespace(dwFileAttributes=0x400 | 0x10)),
    )
    close = Mock()
    monkeypatch.setattr(secure_io, "_windows_close", close)

    with pytest.raises(secure_io.UnsafeWorkspacePathError, match="reparse point"):
        secure_io._windows_open_directory(object(), "redirect", create=False)

    close.assert_called_once_with(api, [handle])


def test_substituted_reparse_point_is_rejected_before_child_write(monkeypatch):
    api = object()
    reparse_handle = object()
    monkeypatch.setattr(secure_io, "_windows_api", lambda: api)
    open_relative = Mock(return_value=reparse_handle)
    monkeypatch.setattr(secure_io, "_windows_open_relative", open_relative)
    monkeypatch.setattr(
        secure_io,
        "_windows_file_info",
        Mock(return_value=SimpleNamespace(dwFileAttributes=0x400 | 0x10)),
    )
    close = Mock()
    monkeypatch.setattr(secure_io, "_windows_close", close)
    with pytest.raises(secure_io.UnsafeWorkspacePathError):
        parent = secure_io._windows_open_directory(object(), "redirect", create=False)
        secure_io._windows_open_relative(
            api, parent, "new.txt", directory=False, disposition=2
        )
    assert open_relative.call_count == 1
    close.assert_called_once_with(api, [reparse_handle])


def test_native_junction_traversal_outside_workspace_is_rejected(tmp_path):
    _require_windows()
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("outside", encoding="utf-8")
    _create_junction_or_skip(workspace / "redirect", outside)

    io = secure_io.SecureWorkspaceIO()
    with pytest.raises(secure_io.UnsafeWorkspacePathError):
        io.read_file(workspace, "redirect/secret.txt")
    with pytest.raises(secure_io.UnsafeWorkspacePathError):
        io.write_file(workspace, "redirect/new.txt", "blocked", allow_overwrite=False)

    assert not (outside / "new.txt").exists()
    assert (outside / "secret.txt").read_text(encoding="utf-8") == "outside"


def test_native_hard_link_is_rejected_for_read_and_overwrite(tmp_path):
    _require_windows()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    original = workspace / "original.txt"
    original.write_text("preserve", encoding="utf-8")
    linked = workspace / "linked.txt"
    try:
        os.link(original, linked)
    except OSError as error:
        pytest.skip(f"The temporary filesystem cannot create hard links: {error}")

    io = secure_io.SecureWorkspaceIO()
    with pytest.raises(secure_io.UnsafeWorkspacePathError, match="hard links"):
        io.read_file(workspace, "linked.txt")
    with pytest.raises(secure_io.UnsafeWorkspacePathError, match="hard links"):
        io.write_file(workspace, "linked.txt", "changed", allow_overwrite=True)

    assert original.read_text(encoding="utf-8") == "preserve"
    assert linked.read_text(encoding="utf-8") == "preserve"


def test_native_directory_substitution_is_blocked_while_handles_are_held(
    tmp_path,
):
    _require_windows()
    workspace = tmp_path / "workspace"
    directory = workspace / "nested"
    moved = workspace / "moved"
    workspace.mkdir()
    directory.mkdir()
    (tmp_path / "outside").mkdir()
    io = secure_io.SecureWorkspaceIO()
    api, handles = secure_io._windows_parent(
        workspace, ("nested",), create=False
    )
    try:
        try:
            os.rename(directory, moved)
        except OSError as error:
            if getattr(error, "winerror", None) != 32:
                pytest.skip(
                    "The filesystem did not report a sharing violation for the "
                    f"held directory handle: {error}"
                )
        else:
            pytest.fail("A directory was renamed while its secure handle was held")

        io.write_file(workspace, "nested/result.txt", "inside", allow_overwrite=False)
        assert (directory / "result.txt").read_text(encoding="utf-8") == "inside"
        assert not (moved / "result.txt").exists()
    finally:
        secure_io._windows_close(api, handles)
