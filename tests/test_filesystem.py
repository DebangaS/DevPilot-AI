
import pytest

from app.tools import filesystem
from app.tools.filesystem import (
    list_files,
    read_file,
    safe_path,
    write_file,
)


@pytest.fixture
def isolated_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    return tmp_path


def test_write_and_read(isolated_workspace):
    write_file("test.py", "print('Hello DevPilot')")
    assert read_file("test.py") == "print('Hello DevPilot')"


def test_list_files(isolated_workspace):
    write_file("test.py", "print('Hello DevPilot')")
    assert "test.py" in list_files()


def test_block_outside_access(isolated_workspace):
    with pytest.raises(ValueError):
        safe_path("../.env")
