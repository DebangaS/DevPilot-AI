import json
import os
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from app.agent import history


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
    assert junction.is_junction()


def test_default_database_is_outside_workspace():
    project_root = Path(__file__).resolve().parents[1]
    workspace = project_root / "workspace"

    assert history.HISTORY_DB_PATH.is_relative_to(project_root)
    assert not history.HISTORY_DB_PATH.is_relative_to(workspace)


def test_history_persists_run_fields_and_sanitized_report(tmp_path, monkeypatch):
    database = tmp_path / "history.sqlite3"
    monkeypatch.setattr(history, "HISTORY_DB_PATH", database)
    report = {
        "objective": "Publish API_KEY=objective-secret",
        "status": "unverified",
        "tasks": [{"output": "password=task-secret", "attempts": 1}],
    }

    saved = history.save_run(
        report["objective"], report["status"], report
    )

    assert database.is_file()
    assert saved["run_id"]
    datetime.fromisoformat(saved["timestamp"])
    stored = history.list_runs()
    assert stored == [saved]
    serialized = json.dumps(stored)
    assert "objective-secret" not in serialized
    assert "task-secret" not in serialized
    assert stored[0]["report"]["tasks"][0]["attempts"] == 1


def test_history_retrieval_limits_are_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DB_PATH", tmp_path / "history.sqlite3")
    for index in range(25):
        history.save_run(str(index), "unverified", {"objective": str(index)})

    assert len(history.list_runs()) == 20
    assert len(history.list_runs(100)) == 25
    with pytest.raises(ValueError):
        history.list_runs(0)
    with pytest.raises(ValueError):
        history.list_runs(101)


def test_history_read_does_not_create_missing_storage(tmp_path, monkeypatch):
    database = tmp_path / "missing" / "history.sqlite3"
    monkeypatch.setattr(history, "HISTORY_DB_PATH", database)

    assert history.list_runs() == []
    assert not database.parent.exists()
    assert not database.exists()


def test_history_read_does_not_create_missing_table(tmp_path, monkeypatch):
    database = tmp_path / "history.sqlite3"
    database.touch()
    database.chmod(0o600)
    monkeypatch.setattr(history, "HISTORY_DB_PATH", database)

    assert history.list_runs() == []
    with sqlite3.connect(database) as connection:
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    assert tables == []


def test_history_rejects_junction_database_directory(tmp_path, monkeypatch):
    project = tmp_path / "project"
    outside = tmp_path / "outside"
    project.mkdir()
    outside.mkdir()
    database = project / ".devpilot" / "task_history.sqlite3"
    _create_junction_or_skip(database.parent, outside)
    monkeypatch.setattr(history, "HISTORY_DB_PATH", database)

    with pytest.raises(sqlite3.OperationalError, match="security validation"):
        history.save_run("objective", "succeeded", {"status": "succeeded"})
    assert not (outside / database.name).exists()


def test_history_rejects_symlink_database_file(tmp_path, monkeypatch):
    project = tmp_path / "project"
    directory = project / ".devpilot"
    directory.mkdir(parents=True)
    outside_database = tmp_path / "outside.sqlite3"
    outside_database.touch()
    database = directory / "task_history.sqlite3"
    try:
        database.symlink_to(outside_database)
    except OSError as error:
        pytest.skip(f"The test account cannot create file symlinks: {error}")
    monkeypatch.setattr(history, "HISTORY_DB_PATH", database)

    with pytest.raises(sqlite3.OperationalError, match="security validation"):
        history.save_run("objective", "succeeded", {"status": "succeeded"})
    assert outside_database.stat().st_size == 0


@pytest.mark.skipif(os.name == "nt", reason="Tests POSIX directory permission policy.")
def test_history_fails_closed_for_writable_non_sticky_parent(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    project.chmod(0o777)
    database = project / ".devpilot" / "task_history.sqlite3"
    monkeypatch.setattr(history, "HISTORY_DB_PATH", database)

    with pytest.raises(sqlite3.OperationalError, match="writable by untrusted users"):
        history.save_run("objective", "succeeded", {"status": "succeeded"})

    assert not database.parent.exists()
    assert not database.exists()


@pytest.mark.skipif(os.name == "nt", reason="Tests POSIX storage directory permissions.")
def test_history_rejects_group_or_world_writable_storage_directory(
    tmp_path, monkeypatch
):
    project = tmp_path / "project"
    storage = project / ".devpilot"
    storage.mkdir(parents=True)
    storage.chmod(0o777)
    database = storage / "task_history.sqlite3"
    monkeypatch.setattr(history, "HISTORY_DB_PATH", database)

    with pytest.raises(sqlite3.OperationalError, match="directories cannot be"):
        history.save_run("objective", "succeeded", {"status": "succeeded"})

    assert not database.exists()


@pytest.mark.skipif(os.name == "nt", reason="Tests POSIX sticky-directory semantics.")
def test_history_allows_sticky_parent_owned_entry_and_privates_storage(
    tmp_path, monkeypatch
):
    shared_parent = tmp_path / "shared"
    shared_parent.mkdir()
    shared_parent.chmod(0o1777)
    database = shared_parent / ".devpilot" / "task_history.sqlite3"
    monkeypatch.setattr(history, "HISTORY_DB_PATH", database)

    history.save_run("objective", "succeeded", {"status": "succeeded"})

    assert len(history.list_runs()) == 1
    assert database.parent.stat().st_mode & 0o077 == 0
    assert database.stat().st_mode & 0o077 == 0
