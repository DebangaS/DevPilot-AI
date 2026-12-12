
from pathlib import Path

WORKSPACE = Path("workspace").resolve()


def safe_path(path: str) -> Path:
    target = (WORKSPACE / path).resolve()

    if not target.is_relative_to(WORKSPACE):
        raise ValueError("Access outside workspace is prohibited")

    return target


def list_files(path: str = ".") -> list[str]:
    target = safe_path(path)

    if not target.is_dir():
        raise ValueError("Directory not found")

    return [item.name for item in target.iterdir()]


def read_file(path: str) -> str:
    target = safe_path(path)

    if not target.is_file():
        raise ValueError("File not found")

    return target.read_text(encoding="utf-8")


def write_file(path: str, content: str) -> str:
    target = safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

    return f"File saved: {path}"
