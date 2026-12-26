"""Guard against publishing private or restricted data in this public repository.

The Fister collection is research-only: its files and routes must never be committed, and
only aggregated results may be published. This check fails when a tracked file:

- is an activity, route or archive file (.tcx, .gpx, .fit, .zip) outside tests/fixtures/;
- lives under data/raw/ (downloaded datasets);
- is larger than 2 MB, outside the public fixtures of tests/fixtures/fitparse/;
- is a result under docs/results/ containing something that looks like a coordinate
  (a number with 4 or more decimals).

Usage: uv run python scripts/check_data.py
"""

import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
ACTIVITY_SUFFIXES = {".tcx", ".gpx", ".fit", ".zip"}
FIXTURES = PurePosixPath("tests/fixtures")
LARGE_FILE_ALLOWED = PurePosixPath("tests/fixtures/fitparse")
RAW_DATA = PurePosixPath("data/raw")
RESULTS = PurePosixPath("docs/results")
MAX_SIZE_BYTES = 2 * 1024 * 1024
COORDINATE = re.compile(r"-?\b\d{1,3}\.\d{4,}\b")


def tracked_files() -> list[PurePosixPath]:
    output = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout
    return [PurePosixPath(name) for name in output.split("\0") if name]


def problems(files: list[PurePosixPath], root: Path) -> list[str]:
    found = []
    for file in files:
        if file.is_relative_to(RAW_DATA):
            found.append(f"{file}: downloaded datasets under {RAW_DATA}/ must not be committed")
        if file.suffix.lower() in ACTIVITY_SUFFIXES and not file.is_relative_to(FIXTURES):
            found.append(f"{file}: activity files belong in {FIXTURES}/ only (small, public)")
        path = root / file
        if not path.is_file():
            continue
        if path.stat().st_size > MAX_SIZE_BYTES and not file.is_relative_to(LARGE_FILE_ALLOWED):
            found.append(f"{file}: larger than {MAX_SIZE_BYTES // (1024 * 1024)} MB")
        if file.is_relative_to(RESULTS):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if COORDINATE.search(line):
                    found.append(
                        f"{file}:{number}: looks like a coordinate; publish aggregates only"
                    )
    return found


def main() -> int:
    found = problems(tracked_files(), ROOT)
    for problem in found:
        print(problem, file=sys.stderr)
    if found:
        print(f"check_data: {len(found)} problem(s)", file=sys.stderr)
        return 1
    print("check_data: no restricted data in tracked files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
