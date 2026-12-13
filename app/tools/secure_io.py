"""Handle-based workspace I/O that rejects symlinks and reparse points.

Windows operations fail closed if the configured root or any ancestor cannot
be held without delete sharing, or if a handle cannot be proven to refer to
the requested path. This is intentionally conservative: some network shares,
UNC roots, and directories controlled by another process may not support the
required handle semantics. The implementation cannot protect against a
privileged process or kernel component that bypasses normal Windows sharing
rules; the handle checks prevent ordinary path substitution and reparse-point
traversal during an operation.
"""

from __future__ import annotations

import errno
import os
import stat
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path, PureWindowsPath


class UnsafeWorkspacePathError(ValueError):
    """A workspace path cannot be proven to stay inside the workspace."""


class OverwriteAuthorizationError(PermissionError):
    """An existing file cannot be overwritten without an explicit grant."""


@contextmanager
def hold_regular_file(
    root: Path,
    relative_path: str,
    *,
    create: bool = False,
) -> Iterator[None]:
    """Hold a verified regular-file handle while another API opens its path.

    On Windows the held handles deny delete sharing, preventing reparse-point
    replacement between validation and a path-based consumer opening the file.
    """
    components = tuple(relative_path.split("/"))
    if not components or any(
        not component or component in {".", ".."} or "\\" in component
        for component in components
    ):
        raise UnsafeWorkspacePathError("Invalid secure file path.")

    if os.name == "nt":
        api, handles = _windows_parent(root, components[:-1], create=create)
        target = None
        try:
            try:
                target = _windows_open_relative(
                    api,
                    handles[-1],
                    components[-1],
                    directory=False,
                    disposition=1,
                    write_access=create,
                )
            except FileNotFoundError:
                if not create:
                    raise
                target = _windows_open_relative(
                    api,
                    handles[-1],
                    components[-1],
                    directory=False,
                    disposition=2,
                    write_access=True,
                )
            _windows_check_regular_file(api, target)
            yield
        finally:
            if target is not None:
                _windows_close(api, [target])
            _windows_close(api, handles)
        return

    if (
        not hasattr(os, "O_NOFOLLOW")
        or not hasattr(os, "O_DIRECTORY")
        or not hasattr(os, "geteuid")
    ):
        raise UnsafeWorkspacePathError(
            "Secure task history requires no-follow directory handles."
        )

    descriptors = _posix_root_chain(root, create=False)
    descriptor = None
    try:
        for parent, child in pairwise(descriptors):
            _posix_check_entry_permissions(parent, os.fstat(child))

        effective_uid = _posix_effective_uid()
        directory_flag = int(vars(os)["O_DIRECTORY"])
        directory_components = components[:-1]
        for index, component in enumerate(directory_components):
            is_storage_directory = index == len(directory_components) - 1
            parent = descriptors[-1]
            _posix_check_entry_permissions(parent, None)
            flags = os.O_RDONLY | directory_flag | os.O_NOFOLLOW
            try:
                child = os.open(component, flags, dir_fd=parent)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(component, 0o700, dir_fd=parent)
                except FileExistsError:
                    pass
                child = os.open(component, flags, dir_fd=parent)
            except OSError as error:
                _raise_no_follow_error(error)
                raise

            child_info = _posix_fstat_or_close(child)
            try:
                _posix_check_entry_permissions(parent, child_info)
                if not stat.S_ISDIR(child_info.st_mode) or child_info.st_uid != effective_uid:
                    raise UnsafeWorkspacePathError(
                        "Task history directories must be owned by the service user."
                    )
                if is_storage_directory and child_info.st_mode & (
                    stat.S_IWGRP | stat.S_IWOTH
                ):
                    raise UnsafeWorkspacePathError(
                        "Task history directories cannot be group- or world-writable."
                    )
                if is_storage_directory and not create and child_info.st_mode & 0o077:
                    raise UnsafeWorkspacePathError(
                        "Read-only task history requires a private storage directory."
                    )
                if create and is_storage_directory:
                    os.fchmod(child, 0o700)
            except Exception:
                os.close(child)
                raise
            descriptors.append(child)

        parent = descriptors[-1]
        flags = os.O_RDWR if create else os.O_RDONLY
        flags |= os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        if create:
            flags |= os.O_CREAT
        try:
            descriptor = os.open(
                components[-1], flags, 0o600, dir_fd=parent
            )
        except OSError as error:
            _raise_no_follow_error(error)
            raise
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != effective_uid
        ):
            raise UnsafeWorkspacePathError(
                "Task history requires a service-owned regular file without hard links."
            )
        if create:
            if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise UnsafeWorkspacePathError(
                    "Task history files cannot be group- or world-writable."
                )
            os.fchmod(descriptor, 0o600)
        elif info.st_mode & 0o077:
            raise UnsafeWorkspacePathError(
                "Task history files must not be accessible to group or other users."
            )
        yield
    finally:
        if descriptor is not None:
            os.close(descriptor)
        _close_fds(descriptors)


def _posix_check_entry_permissions(parent_fd: int, child_info) -> None:
    """Ensure untrusted UIDs cannot replace a directory entry in ``parent_fd``."""
    parent_info = os.fstat(parent_fd)
    effective_uid = _posix_effective_uid()
    trusted_owners = {effective_uid, 0}  # Service UID and root-owned system directories.
    if parent_info.st_uid not in trusted_owners:
        raise UnsafeWorkspacePathError(
            "Task history path has an ancestor owned by an untrusted user."
        )

    other_write = parent_info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
    if not other_write:
        return
    sticky = parent_info.st_mode & stat.S_ISVTX
    if not sticky:
        raise UnsafeWorkspacePathError(
            "Task history path has a parent writable by untrusted users."
        )
    if child_info is not None and child_info.st_uid not in trusted_owners:
        raise UnsafeWorkspacePathError(
            "Sticky parent does not protect an entry owned by a trusted UID."
        )


def _posix_effective_uid() -> int:
    effective_uid = vars(os).get("geteuid")
    if not callable(effective_uid):
        raise UnsafeWorkspacePathError(
            "Secure task history requires POSIX effective-user ownership checks."
        )
    return int(effective_uid())


def _posix_root_chain(root: Path, create: bool) -> list[int]:
    import errno

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptors: list[int] = [os.open(root.anchor or "/", flags)]
    try:
        absolute_root = Path(os.path.abspath(root))
        for component in absolute_root.parts[1:]:
            try:
                descriptor = os.open(component, flags, dir_fd=descriptors[-1])
            except FileNotFoundError:
                if not create:
                    raise
                os.mkdir(component, dir_fd=descriptors[-1])
                descriptor = os.open(component, flags, dir_fd=descriptors[-1])
            except OSError as error:
                if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                    raise UnsafeWorkspacePathError(
                        "Workspace contains a symlink or non-directory component."
                    ) from error
                raise
            if not stat.S_ISDIR(_posix_fstat_or_close(descriptor).st_mode):
                os.close(descriptor)
                raise UnsafeWorkspacePathError("Workspace component is not a directory.")
            descriptors.append(descriptor)
        return descriptors
    except Exception:
        _close_fds(descriptors)
        raise


def _close_fds(descriptors: list[int]) -> None:
    for descriptor in reversed(descriptors):
        try:
            os.close(descriptor)
        except OSError:
            pass


def _posix_fstat_or_close(descriptor: int) -> os.stat_result:
    """Close a newly opened descriptor if inspecting it fails."""
    try:
        return os.fstat(descriptor)
    except Exception:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise


def _posix_walk_directories(
    root: Path,
    components: tuple[str, ...],
    *,
    create: bool,
) -> list[int]:
    descriptors = _posix_root_chain(root, create)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        for component in components:
            try:
                descriptor = os.open(component, flags, dir_fd=descriptors[-1])
            except FileNotFoundError:
                if not create:
                    raise
                os.mkdir(component, dir_fd=descriptors[-1])
                descriptor = os.open(component, flags, dir_fd=descriptors[-1])
            except OSError as error:
                if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                    raise UnsafeWorkspacePathError(
                        "Workspace path contains a symlink or non-directory component."
                    ) from error
                raise
            descriptors.append(descriptor)
        return descriptors
    except Exception:
        _close_fds(descriptors)
        raise


def _posix_validate(root: Path, components: tuple[str, ...]) -> None:
    if not components:
        raise UnsafeWorkspacePathError("A file path is required.")
    try:
        descriptors = _posix_walk_directories(root, components[:-1], create=False)
    except FileNotFoundError:
        return
    try:
        try:
            descriptor = os.open(
                components[-1],
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=descriptors[-1],
            )
        except FileNotFoundError:
            return
        except OSError as error:
            if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise UnsafeWorkspacePathError(
                    "Workspace path contains a symlink or reparse point."
                ) from error
            raise
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise UnsafeWorkspacePathError(
                    "Authorized overwrite targets must be regular, unlinked files."
                )
        finally:
            os.close(descriptor)
    finally:
        _close_fds(descriptors)


def _posix_read(root: Path, components: tuple[str, ...]) -> str:
    descriptors = _posix_walk_directories(root, components[:-1], create=False)
    try:
        descriptor = os.open(
            components[-1],
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=descriptors[-1],
        )
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise UnsafeWorkspacePathError(
                    "Workspace reads require a regular file without hard links."
                )
            with os.fdopen(descriptor, "r", encoding="utf-8", closefd=False) as file:
                return file.read()
        finally:
            os.close(descriptor)
    except OSError as error:
        _raise_no_follow_error(error)
        raise
    finally:
        _close_fds(descriptors)


def _raise_no_follow_error(error: OSError) -> None:
    import errno

    if error.errno in {errno.ELOOP, errno.ENOTDIR}:
        raise UnsafeWorkspacePathError(
            "Workspace path contains a symlink or non-directory component."
        ) from error


def _posix_write(
    root: Path,
    components: tuple[str, ...],
    content: str,
    allow_overwrite: bool,
) -> None:
    import errno

    descriptors = _posix_walk_directories(root, components[:-1], create=True)
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    if not allow_overwrite:
        flags |= os.O_EXCL
    try:
        try:
            descriptor = os.open(components[-1], flags, 0o600, dir_fd=descriptors[-1])
        except FileExistsError as error:
            if not allow_overwrite:
                raise OverwriteAuthorizationError(
                    "Overwriting existing workspace files requires explicit authorization."
                ) from error
            raise
        except OSError as error:
            if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise UnsafeWorkspacePathError(
                    "Workspace path contains a symlink or non-directory component."
                ) from error
            raise
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise UnsafeWorkspacePathError(
                    "Workspace writes require a regular file without hard links."
                )
            os.ftruncate(descriptor, 0)
            with os.fdopen(descriptor, "w", encoding="utf-8", closefd=False) as file:
                file.write(content)
                file.flush()
        finally:
            os.close(descriptor)
    finally:
        _close_fds(descriptors)


def _windows_api():
    import ctypes
    from ctypes import wintypes

    class UnicodeString(ctypes.Structure):
        _fields_ = [
            ("Length", wintypes.USHORT),
            ("MaximumLength", wintypes.USHORT),
            ("Buffer", wintypes.LPWSTR),
        ]

    class ObjectAttributes(ctypes.Structure):
        _fields_ = [
            ("Length", wintypes.ULONG),
            ("RootDirectory", wintypes.HANDLE),
            ("ObjectName", ctypes.POINTER(UnicodeString)),
            ("Attributes", wintypes.ULONG),
            ("SecurityDescriptor", ctypes.c_void_p),
            ("SecurityQualityOfService", ctypes.c_void_p),
        ]

    class IoStatusBlock(ctypes.Structure):
        _fields_ = [("Status", ctypes.c_void_p), ("Information", ctypes.c_size_t)]

    class FileTime(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    class ByHandleFileInformation(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", wintypes.DWORD),
            ("ftCreationTime", FileTime),
            ("ftLastAccessTime", FileTime),
            ("ftLastWriteTime", FileTime),
            ("dwVolumeSerialNumber", wintypes.DWORD),
            ("nFileSizeHigh", wintypes.DWORD),
            ("nFileSizeLow", wintypes.DWORD),
            ("nNumberOfLinks", wintypes.DWORD),
            ("nFileIndexHigh", wintypes.DWORD),
            ("nFileIndexLow", wintypes.DWORD),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.GetFileInformationByHandle.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ByHandleFileInformation),
    ]
    kernel32.GetFileInformationByHandle.restype = wintypes.BOOL
    kernel32.GetFinalPathNameByHandleW.argtypes = [
        wintypes.HANDLE,
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
    ]
    kernel32.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.WriteFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    kernel32.WriteFile.restype = wintypes.BOOL
    kernel32.ReadFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    kernel32.ReadFile.restype = wintypes.BOOL
    kernel32.SetFilePointerEx.argtypes = [
        wintypes.HANDLE,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_longlong),
        wintypes.DWORD,
    ]
    kernel32.SetFilePointerEx.restype = wintypes.BOOL
    kernel32.SetEndOfFile.argtypes = [wintypes.HANDLE]
    kernel32.SetEndOfFile.restype = wintypes.BOOL
    ntdll.NtCreateFile.restype = ctypes.c_long
    ntdll.NtCreateFile.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.ULONG,
        ctypes.POINTER(ObjectAttributes),
        ctypes.POINTER(IoStatusBlock),
        ctypes.c_void_p,
        wintypes.ULONG,
        wintypes.ULONG,
        wintypes.ULONG,
        wintypes.ULONG,
        ctypes.c_void_p,
        wintypes.ULONG,
    ]
    ntdll.NtQueryDirectoryFile.restype = ctypes.c_long
    ntdll.NtQueryDirectoryFile.argtypes = [
        wintypes.HANDLE,
        wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(IoStatusBlock),
        ctypes.c_void_p,
        wintypes.ULONG,
        ctypes.c_int,
        wintypes.BOOLEAN,
        ctypes.POINTER(UnicodeString),
        wintypes.BOOLEAN,
    ]
    return ctypes, wintypes, kernel32, ntdll, UnicodeString, ObjectAttributes, IoStatusBlock, ByHandleFileInformation


def _windows_raise_status(status: int) -> None:
    code = status & 0xFFFFFFFF
    if code in {0xC000000F, 0xC0000034, 0xC000003A}:
        raise FileNotFoundError("Workspace entry not found.")
    if code == 0xC0000035:
        raise FileExistsError("Workspace entry already exists.")
    if code in {0xC0000101, 0xC0000103}:
        raise UnsafeWorkspacePathError("Workspace path contains a non-directory component.")
    raise OSError(f"Secure Windows filesystem operation failed (NTSTATUS 0x{code:08X}).")


def _windows_file_info(handle):
    _, _, kernel32, _, _, _, _, info_type = _windows_api()
    info = info_type()
    if not kernel32.GetFileInformationByHandle(handle, info):
        raise OSError("Unable to inspect workspace file handle.")
    return info


def _windows_final_path(api, handle) -> str:
    ctypes_module, _, kernel32, _, _, _, _, _ = api
    buffer = ctypes_module.create_unicode_buffer(32768)
    length = kernel32.GetFinalPathNameByHandleW(handle, buffer, len(buffer), 0)
    if not length or length >= len(buffer):
        raise OSError("Unable to validate workspace directory handle.")
    path = buffer.value
    if path.startswith("\\\\?\\UNC\\"):
        path = "\\\\" + path[8:]
    elif path.startswith("\\\\?\\"):
        path = path[4:]
    return path


def _windows_open_directory_path(
    api,
    path: str,
    *,
    grant_child_creation: bool,
    protect_rename: bool,
):
    ctypes_module, _, kernel32, _, _, _, _, _ = api
    access = 0x0001 | 0x0020 | 0x0080 | 0x100000
    if grant_child_creation:
        access |= 0x0002 | 0x0004
    share = 0x00000001 | 0x00000002
    if not protect_rename:
        share |= 0x00000004  # Ancestor handles tolerate unrelated Windows processes.
    handle = kernel32.CreateFileW(
        path,
        access,
        share,
        None,
        3,
        0x02000000 | 0x00200000,
        None,
    )
    invalid = ctypes_module.c_void_p(-1).value
    if handle == invalid:
        raise OSError(
            ctypes_module.get_last_error(),
            "Unable to securely open workspace directory.",
        )
    try:
        info = _windows_file_info(handle)
        if not info.dwFileAttributes & 0x10 or info.dwFileAttributes & 0x400:
            raise UnsafeWorkspacePathError(
                "Workspace directory is a reparse point or not a directory."
            )
        if not _same_windows_path(_windows_final_path(api, handle), path):
            raise UnsafeWorkspacePathError(
                "Workspace directory resolved outside its configured path."
            )
    except Exception:
        kernel32.CloseHandle(handle)
        raise
    return handle


def _same_windows_path(actual: str, expected: str) -> bool:
    import ntpath

    return ntpath.normcase(ntpath.normpath(actual)) == ntpath.normcase(
        ntpath.normpath(expected)
    )


def _windows_open_root(root: Path, create: bool):
    api = _windows_api()
    ctypes_module, _, kernel32, _, _, _, _, _ = api
    absolute = PureWindowsPath(os.path.abspath(root))
    anchor = absolute.anchor
    if not anchor or not (absolute.drive or absolute.root):
        raise UnsafeWorkspacePathError("Unsupported Windows workspace root.")
    share = 0x00000001 | 0x00000002  # Share read/write; deny rename/delete while held.
    options = 0x02000000 | 0x00200000  # Backup semantics + open reparse point.
    current = kernel32.CreateFileW(
        anchor,
        0x0001 | 0x0020 | 0x0080,
        share,
        None,
        3,
        options,
        None,
    )
    invalid = ctypes_module.c_void_p(-1).value
    if current == invalid:
        raise OSError("Unable to securely open workspace root.")
    handles = [current]
    try:
        info = _windows_file_info(current)
        if not info.dwFileAttributes & 0x10 or info.dwFileAttributes & 0x400:
            raise UnsafeWorkspacePathError("Workspace root is a reparse point or not a directory.")
        root_components = absolute.parts[1:]
        current_path = anchor
        for index, component in enumerate(root_components):
            current_path = str(PureWindowsPath(current_path, component))
            child = _windows_open_directory_path(
                api,
                current_path,
                grant_child_creation=create and index == len(root_components) - 1,
                protect_rename=True,
            )
            handles.append(child)
            current = child
        return api, handles
    except Exception:
        _windows_close(api, handles)
        raise


def _windows_open_relative(
    api,
    parent,
    name: str,
    *,
    directory: bool,
    disposition: int,
    write_access: bool = True,
):
    ctypes_module, wintypes, _, ntdll, unicode_type, object_type, iosb_type, _ = api
    name_buffer = ctypes_module.create_unicode_buffer(name)
    name_length = len(name.encode("utf-16-le"))
    unicode_name = unicode_type(
        name_length,
        name_length + 2,
        ctypes_module.cast(name_buffer, wintypes.LPWSTR),
    )
    attributes = object_type(
        ctypes_module.sizeof(object_type),
        parent,
        ctypes_module.pointer(unicode_name),
        0x40,  # OBJ_CASE_INSENSITIVE
        None,
        None,
    )
    io_status = iosb_type()
    output = wintypes.HANDLE()
    directory_access = 0x0001 | 0x0020 | 0x0080 | 0x100000
    if directory and write_access:
        directory_access |= 0x0002 | 0x0004
    file_access = (
        0x0001 | 0x0002 | 0x0080 | 0x100000
        if write_access
        else 0x0001 | 0x0080 | 0x100000
    )
    desired_access = directory_access if directory else file_access
    share = 0x00000001 | 0x00000002
    options = 0x00200000 | 0x00000020 | (0x00000001 if directory else 0x00000040)
    file_attributes = 0x00000010 if directory else 0x00000080
    status = ntdll.NtCreateFile(
        ctypes_module.byref(output),
        desired_access,
        ctypes_module.byref(attributes),
        ctypes_module.byref(io_status),
        None,
        file_attributes,
        share,
        disposition,
        options,
        None,
        0,
    )
    if status < 0:
        _windows_raise_status(status)
    return output


def _windows_open_directory(
    parent,
    name: str,
    create: bool,
    *,
    grant_child_creation: bool = False,
):
    api = _windows_api()
    try:
        handle = _windows_open_relative(
            api,
            parent,
            name,
            directory=True,
            disposition=1,
            write_access=grant_child_creation,
        )
    except FileNotFoundError:
        if not create:
            raise
        try:
            handle = _windows_open_relative(
                api,
                parent,
                name,
                directory=True,
                disposition=2,
                write_access=grant_child_creation,
            )
        except FileExistsError:
            handle = _windows_open_relative(
                api,
                parent,
                name,
                directory=True,
                disposition=1,
                write_access=grant_child_creation,
            )
    try:
        info = _windows_file_info(handle)
        if not info.dwFileAttributes & 0x10 or info.dwFileAttributes & 0x400:
            raise UnsafeWorkspacePathError(
                "Workspace directory contains a reparse point."
            )
    except Exception:
        _windows_close(api, [handle])
        raise
    return handle


def _windows_close(api, handles) -> None:
    _, _, kernel32, _, _, _, _, _ = api
    for handle in reversed(handles):
        kernel32.CloseHandle(handle)


def _windows_parent(root: Path, components: tuple[str, ...], create: bool):
    api, handles = _windows_open_root(root, create)
    try:
        for component in components:
            handle = _windows_open_directory(
                handles[-1],
                component,
                create,
                grant_child_creation=create,
            )
            handles.append(handle)
        return api, handles
    except Exception:
        _windows_close(api, handles)
        raise


def _windows_validate(root: Path, components: tuple[str, ...]) -> None:
    if not components:
        raise UnsafeWorkspacePathError("A file path is required.")
    try:
        api, handles = _windows_parent(root, components[:-1], create=False)
    except FileNotFoundError:
        return
    try:
        try:
            handle = _windows_open_relative(
                api,
                handles[-1],
                components[-1],
                directory=False,
                disposition=1,
                write_access=False,
            )
        except FileNotFoundError:
            return
        try:
            info = _windows_file_info(handle)
            if info.dwFileAttributes & (0x10 | 0x400) or info.nNumberOfLinks != 1:
                raise UnsafeWorkspacePathError(
                    "Overwrite target is a reparse point, directory, or hard link."
                )
        finally:
            _windows_close(api, [handle])
    finally:
        _windows_close(api, handles)


def _windows_open_file(api, parent, name: str, allow_overwrite: bool):
    try:
        if allow_overwrite:
            try:
                return _windows_open_relative(
                    api, parent, name, directory=False, disposition=1
                )
            except FileNotFoundError:
                try:
                    return _windows_open_relative(
                        api, parent, name, directory=False, disposition=2
                    )
                except FileExistsError:
                    return _windows_open_relative(
                        api, parent, name, directory=False, disposition=1
                    )
        return _windows_open_relative(api, parent, name, directory=False, disposition=2)
    except FileExistsError as error:
        raise OverwriteAuthorizationError(
            "Overwriting existing workspace files requires explicit authorization."
        ) from error


def _windows_check_regular_file(api, handle) -> None:
    info = _windows_file_info(handle)
    if info.dwFileAttributes & (0x10 | 0x400) or info.nNumberOfLinks != 1:
        raise UnsafeWorkspacePathError(
            "Workspace files must be regular files without reparse points or hard links."
        )


def _windows_write(root: Path, components: tuple[str, ...], content: str, allow: bool) -> None:
    api = _windows_api()
    ctypes_module, wintypes, kernel32, _, _, _, _, _ = api
    api, handles = _windows_parent(root, components[:-1], create=True)
    target = None
    try:
        target = _windows_open_file(api, handles[-1], components[-1], allow)
        _windows_check_regular_file(api, target)
        if not kernel32.SetFilePointerEx(target, 0, None, 0) or not kernel32.SetEndOfFile(target):
            raise OSError("Unable to prepare authorized workspace file handle.")
        data = content.encode("utf-8")
        offset = 0
        while offset < len(data):
            written = wintypes.DWORD()
            chunk = data[offset:]
            chunk_buffer = ctypes_module.create_string_buffer(chunk, len(chunk))
            if not kernel32.WriteFile(target, chunk_buffer, len(chunk), ctypes_module.byref(written), None):
                raise OSError("Unable to write workspace file through secure handle.")
            if written.value == 0:
                raise OSError("Workspace write made no progress.")
            offset += written.value
    finally:
        if target is not None:
            _windows_close(api, [target])
        _windows_close(api, handles)


def _windows_read(root: Path, components: tuple[str, ...]) -> str:
    api = _windows_api()
    ctypes_module, wintypes, kernel32, _, _, _, _, _ = api
    api, handles = _windows_parent(root, components[:-1], create=False)
    target = None
    try:
        target = _windows_open_relative(
            api,
            handles[-1],
            components[-1],
            directory=False,
            disposition=1,
            write_access=False,
        )
        _windows_check_regular_file(api, target)
        chunks: list[bytes] = []
        while True:
            buffer = (ctypes_module.c_char * 65536)()
            read = wintypes.DWORD()
            if not kernel32.ReadFile(
                target, buffer, len(buffer), ctypes_module.byref(read), None
            ):
                raise OSError("Unable to read workspace file through secure handle.")
            if read.value == 0:
                break
            chunks.append(bytes(buffer[: read.value]))
        return b"".join(chunks).decode("utf-8")
    finally:
        if target is not None:
            _windows_close(api, [target])
        _windows_close(api, handles)


def _windows_list(root: Path, components: tuple[str, ...]) -> list[str]:
    api = _windows_api()
    ctypes_module, _, _, ntdll, _, _, iosb_type, _ = api
    api, handles = _windows_parent(root, components, create=False)
    try:
        directory = handles[-1]
        output: list[str] = []
        restart = True
        while True:
            buffer = ctypes_module.create_string_buffer(65536)
            io_status = iosb_type()
            status = ntdll.NtQueryDirectoryFile(
                directory,
                None,
                None,
                None,
                ctypes_module.byref(io_status),
                buffer,
                len(buffer),
                12,  # FileNamesInformation
                False,
                None,
                restart,
            )
            restart = False
            status_code = status & 0xFFFFFFFF
            if status_code in {0x80000006, 0xC000000F}:  # No more files / empty directory.
                break
            if status < 0:
                _windows_raise_status(status)
            offset = 0
            raw = buffer.raw
            while True:
                next_offset, _, name_length = struct.unpack_from("<III", raw, offset)
                name = raw[offset + 12 : offset + 12 + name_length].decode("utf-16-le")
                if name not in {".", ".."}:
                    output.append(name)
                if not next_offset:
                    break
                offset += next_offset
        return output
    finally:
        _windows_close(api, handles)


class SecureWorkspaceIO:
    """Platform-specific handle-based workspace operations."""

    def validate_path(self, root: Path, normalized_path: str) -> None:
        components = tuple(normalized_path.split("/"))
        if os.name == "nt":
            _windows_validate(root, components)
        else:
            _posix_validate(root, components)

    def read_file(self, root: Path, normalized_path: str) -> str:
        components = tuple(normalized_path.split("/"))
        if os.name == "nt":
            return _windows_read(root, components)
        return _posix_read(root, components)

    def write_file(
        self,
        root: Path,
        normalized_path: str,
        content: str,
        allow_overwrite: bool,
    ) -> None:
        components = tuple(normalized_path.split("/"))
        if os.name == "nt":
            _windows_write(root, components, content, allow_overwrite)
        else:
            _posix_write(root, components, content, allow_overwrite)

    def list_files(self, root: Path, normalized_path: str) -> list[str]:
        components = () if normalized_path == "." else tuple(normalized_path.split("/"))
        if os.name == "nt":
            return _windows_list(root, components)
        descriptors = _posix_walk_directories(root, components, create=False)
        try:
            return os.listdir(descriptors[-1])
        finally:
            _close_fds(descriptors)


SECURE_WORKSPACE_IO = SecureWorkspaceIO()
