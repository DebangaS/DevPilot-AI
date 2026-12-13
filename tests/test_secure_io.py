import ctypes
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


def test_windows_open_directory_closes_handle_if_inspection_raises(monkeypatch):
    api = object()
    handle = object()
    monkeypatch.setattr(secure_io, "_windows_api", lambda: api)
    monkeypatch.setattr(secure_io, "_windows_open_relative", Mock(return_value=handle))
    monkeypatch.setattr(
        secure_io,
        "_windows_file_info",
        Mock(side_effect=OSError("handle inspection failed")),
    )
    close = Mock()
    monkeypatch.setattr(secure_io, "_windows_close", close)

    with pytest.raises(OSError, match="inspection failed"):
        secure_io._windows_open_directory(object(), "child", create=False)

    close.assert_called_once_with(api, [handle])


def _mock_windows_path_api(handle):
    close = Mock()
    kernel = SimpleNamespace(CreateFileW=Mock(return_value=handle), CloseHandle=close)
    return (ctypes, None, kernel, None, None, None, None, None), close


def test_windows_open_directory_path_closes_handle_if_info_raises(monkeypatch):
    handle = object()
    api, close = _mock_windows_path_api(handle)
    monkeypatch.setattr(
        secure_io,
        "_windows_file_info",
        Mock(side_effect=OSError("file information unavailable")),
    )

    with pytest.raises(OSError, match="file information unavailable"):
        secure_io._windows_open_directory_path(
            api,
            "C:\\workspace",
            grant_child_creation=False,
            protect_rename=True,
        )

    close.assert_called_once_with(handle)


def test_windows_open_directory_path_closes_handle_if_final_path_raises(monkeypatch):
    handle = object()
    api, close = _mock_windows_path_api(handle)
    monkeypatch.setattr(
        secure_io,
        "_windows_file_info",
        Mock(return_value=SimpleNamespace(dwFileAttributes=0x10)),
    )
    monkeypatch.setattr(
        secure_io,
        "_windows_final_path",
        Mock(side_effect=OSError("final path unavailable")),
    )

    with pytest.raises(OSError, match="final path unavailable"):
        secure_io._windows_open_directory_path(
            api,
            "C:\\workspace",
            grant_child_creation=False,
            protect_rename=True,
        )

    close.assert_called_once_with(handle)


def _mock_posix_parent_permissions(monkeypatch, uid: int, mode: int) -> None:
    actual_fstat = os.fstat

    def fstat(fd):
        if fd == 123:
            return SimpleNamespace(st_uid=uid, st_mode=mode)
        return actual_fstat(fd)

    monkeypatch.setattr(secure_io.os, "fstat", fstat)
    monkeypatch.setattr(secure_io, "_posix_effective_uid", lambda: 1_000)


def test_posix_rejects_owner_writable_ancestor_owned_by_another_uid(monkeypatch):
    _mock_posix_parent_permissions(monkeypatch, 2_000, 0o040711)

    with pytest.raises(secure_io.UnsafeWorkspacePathError, match="untrusted user"):
        secure_io._posix_check_entry_permissions(
            123, SimpleNamespace(st_uid=1_000)
        )


@pytest.mark.parametrize("parent_uid", [0, 1_000])
def test_posix_sticky_parent_accepts_only_trusted_owners(monkeypatch, parent_uid):
    _mock_posix_parent_permissions(monkeypatch, parent_uid, 0o041777)

    secure_io._posix_check_entry_permissions(
        123, SimpleNamespace(st_uid=1_000)
    )


def test_posix_sticky_parent_rejects_entry_owned_by_untrusted_uid(monkeypatch):
    _mock_posix_parent_permissions(monkeypatch, 0, 0o041777)

    with pytest.raises(secure_io.UnsafeWorkspacePathError, match="trusted UID"):
        secure_io._posix_check_entry_permissions(
            123, SimpleNamespace(st_uid=2_000)
        )


def test_posix_sticky_parent_rejects_untrusted_directory_owner(monkeypatch):
    _mock_posix_parent_permissions(monkeypatch, 2_000, 0o041777)

    with pytest.raises(secure_io.UnsafeWorkspacePathError, match="untrusted user"):
        secure_io._posix_check_entry_permissions(
            123, SimpleNamespace(st_uid=1_000)
        )


def test_posix_root_chain_closes_opened_directory_if_fstat_raises(monkeypatch):
    root = Path(os.path.abspath("root"))
    root_descriptor = 101
    child_descriptor = 102
    opened = iter((root_descriptor, child_descriptor))
    open_file = Mock(side_effect=lambda *args, **kwargs: next(opened))
    close_file = Mock()
    posix_os = SimpleNamespace(**vars(os))
    monkeypatch.setattr(secure_io, "os", posix_os)

    def fail_on_child(descriptor):
        if descriptor == child_descriptor:
            raise OSError("injected fstat failure")
        return os.stat_result((0,) * 10)

    posix_os.open = open_file
    posix_os.fstat = fail_on_child
    posix_os.close = close_file

    with pytest.raises(OSError, match="injected fstat failure"):
        secure_io._posix_root_chain(root, create=False)

    assert [call.args[0] for call in close_file.call_args_list] == [
        child_descriptor,
        root_descriptor,
    ]


def test_posix_regular_file_path_closes_opened_directory_if_fstat_raises(monkeypatch):
    root = Path("workspace")
    parent_descriptor = 201
    child_descriptor = 202
    close_file = Mock()
    posix_os = SimpleNamespace(**vars(os))
    posix_os.name = "posix"
    posix_os.O_NOFOLLOW = 0x20000
    posix_os.O_DIRECTORY = 0x10000
    posix_os.geteuid = lambda: 1_000
    monkeypatch.setattr(secure_io, "os", posix_os)
    monkeypatch.setattr(
        secure_io,
        "_posix_root_chain",
        Mock(return_value=[parent_descriptor]),
    )
    monkeypatch.setattr(secure_io, "_posix_check_entry_permissions", Mock())
    monkeypatch.setattr(secure_io, "_posix_effective_uid", lambda: 1_000)
    posix_os.open = Mock(return_value=child_descriptor)
    posix_os.fstat = Mock(side_effect=OSError("injected fstat failure"))
    posix_os.close = close_file

    with (
        pytest.raises(OSError, match="injected fstat failure"),
        secure_io.hold_regular_file(root, "nested/file.db", create=True),
    ):
        pytest.fail("The context must not yield after fstat fails")

    assert [call.args[0] for call in close_file.call_args_list] == [
        child_descriptor,
        parent_descriptor,
    ]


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
