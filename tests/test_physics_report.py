import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "physics_report.py"


@pytest.fixture(scope="module")
def report() -> ModuleType:
    spec = importlib.util.spec_from_file_location("physics_report", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_most_recent_rides_are_kept_for_the_test(report: ModuleType) -> None:
    rides = [report.Candidate("2", f"2016-01-{day:02}", f"{day}.tcx") for day in range(10, 0, -1)]
    calibration, test = report.split(rides)
    assert [ride.start[-2:] for ride in calibration] == [f"{day:02}" for day in range(1, 8)]
    assert [ride.start[-2:] for ride in test] == ["08", "09", "10"]


def test_test_rides_are_only_opened_on_request(report: ModuleType) -> None:
    rides = [
        report.Candidate(athlete, f"2016-01-{day:02}", f"{athlete}/{day}.tcx")
        for athlete in ("2", "3")
        for day in range(1, 11)
    ]
    calibration, test = report.rides_to_open(rides, include_test=False)
    assert len(calibration) == 14
    assert test == []
    assert len(report.rides_to_open(rides, include_test=True)[1]) == 6


def test_every_athlete_must_meet_the_target(report: ModuleType) -> None:
    good, bad = [0.01, -0.02, 0.2], [0.06, -0.07, 0.01]
    assert report.meets_target({"2": good, "3": good})
    assert not report.meets_target({"2": good, "3": bad})
    assert not report.meets_target({"2": good, "3": []})
    assert not report.meets_target({})
