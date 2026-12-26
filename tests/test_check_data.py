import importlib.util
from pathlib import Path, PurePosixPath
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_data.py"


@pytest.fixture(scope="module")
def check_data() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_data", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(root: Path, name: str, content: str | bytes = "") -> PurePosixPath:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content)
    return PurePosixPath(name)


def test_clean_files_pass(check_data: ModuleType, tmp_path: Path) -> None:
    files = [
        write(tmp_path, "tests/fixtures/ride.tcx"),
        write(tmp_path, "docs/results/m1.md", "| 2 | 594 | +0.25% |"),
        write(tmp_path, "core/a.py", "x = 1.5\n"),
    ]
    assert check_data.problems(files, tmp_path) == []


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("data/raw/Sport5.zip", "", "must not be committed"),
        ("docs/ride.gpx", "", "belong in tests/fixtures/"),
        ("Sport5/2/12.TCX", "", "belong in tests/fixtures/"),
        ("docs/results/m1.md", "start at 46.55712, 15.64521", "looks like a coordinate"),
        ("docs/big.bin", b"\0" * (2 * 1024 * 1024 + 1), "larger than 2 MB"),
    ],
)
def test_restricted_files_are_reported(
    check_data: ModuleType, tmp_path: Path, name: str, content: str | bytes, message: str
) -> None:
    problems = check_data.problems([write(tmp_path, name, content)], tmp_path)
    assert any(message in problem for problem in problems)


def test_large_public_fit_fixtures_are_allowed(check_data: ModuleType, tmp_path: Path) -> None:
    files = [write(tmp_path, "tests/fixtures/fitparse/a.fit", b"\0" * (3 * 1024 * 1024))]
    assert check_data.problems(files, tmp_path) == []
