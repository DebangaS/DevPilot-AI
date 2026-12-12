
import pytest

from app.tools.filesystem import (
    list_files,
    read_file,
    safe_path,
    write_file,
)


def test_write_and_read():
    write_file("test.py", "print('Hello DevPilot')")
    assert read_file("test.py") == "print('Hello DevPilot')"


def test_list_files():
    assert "test.py" in list_files()


def test_block_outside_access():
    with pytest.raises(ValueError):
        safe_path("../.env")
