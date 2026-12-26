"""Validate the physics engine on real rides: is the simulated time close to the real one?

Protocol, fixed before looking at the test rides:

1. Rides of athletes 2 and 3 of the Fister collection, with position, elevation, power and
   time on at least 90% of the points, more than 20 km and more than 18 km/h while moving.
2. For each athlete, the oldest 70% are for calibration and the most recent 30% for testing.
3. Rides with more than 1 km in a row without power outside descents are left out: their
   sensor or recording failed.
4. The CdA of an athlete is the median of the Chung estimates of the calibration rides. The
   mass and the Crr are assumed.
5. Each ride is replayed with its measured power, and the simulated time is compared with the
   real moving time.

Target: median absolute error below 5% for each athlete, on the test rides.

By default only the calibration rides are evaluated and the result is printed. `--test` also
evaluates the test rides and writes the report. Nothing may be tuned on the test rides. Only
aggregated values are written: no place, no date.

Usage: uv run python scripts/physics_report.py [--test]
Needs data/download_fister.py and data/download_weather.py to have been run.
"""

import argparse
import statistics
import sys
import time
import zipfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import numpy as np
import pandas as pd

from paceptron.ingestion.coverage import channel_coverage
from paceptron.ingestion.errors import IngestionError
from paceptron.ingestion.geo import FloatArray
from paceptron.ingestion.segmentation import Segments, segment_track
from paceptron.ingestion.smoothing import smooth_elevation
from paceptron.ingestion.tcx import parse_tcx
from paceptron.ingestion.track import Track
from paceptron.physics.chung import estimate_cda
from paceptron.physics.forces import DEFAULT_CRR, Rider
from paceptron.physics.replay import (
    RecordedSegments,
    longest_powerless_m,
    record_segments,
    time_error,
)
from paceptron.physics.simulation import simulate
from paceptron.physics.steps import recorded_steps
from paceptron.physics.weather import (
    RIDER_HEIGHT_WIND_FACTOR,
    WeatherSeries,
    headwind_mps,
    track_headwind_mps,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))

from download_weather import file_name, need_for  # noqa: E402

ARCHIVE = ROOT / "data" / "raw" / "Sport5.zip"
WEATHER = ROOT / "data" / "raw" / "weather"
OUTPUT = ROOT / "docs" / "results" / "m2.md"

ATHLETES = ("2", "3")
MIN_DISTANCE_M = 20_000.0
MIN_SPEED_KMH = 18.0
CALIBRATION_SHARE = 0.7
MAX_POWERLESS_M = 1000.0
TARGET = 0.05
WORKERS = 8


class Assumptions(NamedTuple):
    mass_kg: float = 80.0
    crr: float = DEFAULT_CRR
    wind_factor: float = RIDER_HEIGHT_WIND_FACTOR


MAIN = Assumptions()
NO_WIND = Assumptions(wind_factor=0.0)
VARIANTS = {
    "Reference (80 kg, Crr 0.005, wind factor 0.5)": MAIN,
    "Mass 70 kg": Assumptions(mass_kg=70.0),
    "Mass 90 kg": Assumptions(mass_kg=90.0),
    "Crr 0.004": Assumptions(crr=0.004),
    "Crr 0.006": Assumptions(crr=0.006),
    "Wind ignored": NO_WIND,
    "Wind factor 0.25": Assumptions(wind_factor=0.25),
    "Wind factor 0.75": Assumptions(wind_factor=0.75),
    "Wind factor 1": Assumptions(wind_factor=1.0),
}

GRADE_CLASSES = {
    "Descent, steeper than -4%": (-np.inf, -0.04),
    "Descent, -4% to -1%": (-0.04, -0.01),
    "Flat, -1% to 1%": (-0.01, 0.01),
    "Climb, 1% to 4%": (0.01, 0.04),
    "Climb, steeper than 4%": (0.04, np.inf),
}


class Candidate(NamedTuple):
    """A ride that meets rule 1 of the protocol."""

    athlete: str
    start: str
    member: str


@dataclass(frozen=True, eq=False)
class Ride:
    """What is needed to replay a ride, without its positions."""

    athlete: str
    segments: Segments
    recorded: RecordedSegments
    full_headwind_mps: FloatArray
    """Headwind per segment for a wind factor of 1."""
    temperature_c: float
    powerless_m: float
    cda_m2: dict[Assumptions, float]
    """Chung estimates, without the assumptions for which there is none."""


@dataclass(frozen=True, eq=False)
class Replay:
    error: float
    simulated_s: list[float]
    """Per grade class, like `actual_s`."""
    actual_s: list[float]


def split(rides: Iterable[Candidate]) -> tuple[list[Candidate], list[Candidate]]:
    """Oldest rides for calibration, most recent for testing. For one athlete."""
    ordered = sorted(rides, key=lambda ride: (ride.start, ride.member))
    n_calibration = int(CALIBRATION_SHARE * len(ordered))
    return ordered[:n_calibration], ordered[n_calibration:]


def rides_to_open(
    candidates: Sequence[Candidate], include_test: bool
) -> tuple[list[Candidate], list[Candidate]]:
    calibration: list[Candidate] = []
    test: list[Candidate] = []
    for athlete in sorted({ride.athlete for ride in candidates}):
        older, recent = split(ride for ride in candidates if ride.athlete == athlete)
        calibration += older
        if include_test:
            test += recent
    return calibration, test


def meets_target(errors: dict[str, list[float]]) -> bool:
    """True if the median absolute error is below the target for every athlete."""
    return bool(errors) and all(
        bool(values) and statistics.median(map(abs, values)) < TARGET for values in errors.values()
    )


def read_points(member: str) -> Track | None:
    """The track of a bike ride whose channels are complete enough, or None."""
    with zipfile.ZipFile(ARCHIVE) as archive:
        data = archive.read(member)
    try:
        activity = parse_tcx(data, member)
        coverage = channel_coverage(activity.points)
        if activity.sport != "Biking" or not coverage.has_all(
            "position", "elevation", "power", "time"
        ):
            return None
        return Track.from_points(activity.points, member)
    except IngestionError:
        return None


def select(member: str) -> Candidate | None:
    """Rule 1 of the protocol. Only the start time leaves this function."""
    track = read_points(member)
    if track is None or track.time is None:
        return None
    steps = recorded_steps(track)
    distance_m = float(steps.distance_m[steps.moving].sum())
    duration_s = float(steps.duration_s[steps.moving].sum())
    if distance_m <= MIN_DISTANCE_M or distance_m / duration_s * 3.6 <= MIN_SPEED_KMH:
        return None
    return Candidate(PurePosixPath(member).parent.name, str(np.nanmin(track.time)), member)


def load_weather(track: Track) -> WeatherSeries:
    assert track.time is not None
    times = track.time[~np.isnat(track.time)]
    latitude, longitude = np.median(track.latitude_deg), np.median(track.longitude_deg)
    years = sorted({int(str(moment)[:4]) for moment in (times.min(), times.max())})
    table = pd.concat(
        pd.read_csv(WEATHER / file_name(need_for(float(latitude), float(longitude), year)))
        for year in years
    )
    return WeatherSeries(
        time=table["time"].to_numpy(dtype="datetime64[ms]"),
        wind_speed_mps=table["wind_speed_mps"].to_numpy(dtype=np.float64),
        wind_from_deg=table["wind_from_deg"].to_numpy(dtype=np.float64),
        temperature_c=table["temperature_c"].to_numpy(dtype=np.float64),
    )


def prepare(candidate: Candidate, variants: Sequence[Assumptions]) -> Ride:
    """Measure a ride and estimate its CdA under each of the `variants`."""
    track = read_points(candidate.member)
    assert track is not None and track.time is not None
    profile = smooth_elevation(track)
    segments = segment_track(track, profile=profile)
    recorded = record_segments(track, segments)
    weather = load_weather(track)

    timed = ~np.isnat(track.time)
    start = track.time[timed][0]
    seconds = (track.time[timed] - start) / np.timedelta64(1, "s")
    middles = (segments.start_m + segments.end_m) / 2.0
    at_middles = np.interp(middles, track.distance_m[timed], seconds)
    sample = weather.at(start + (at_middles * 1000.0).astype("timedelta64[ms]"))
    temperature = float(sample.temperature_c.mean())

    step_headwind = track_headwind_mps(track, weather, height_factor=1.0)
    estimates = {}
    for assumed in variants:
        try:
            estimates[assumed] = estimate_cda(
                track,
                mass_kg=assumed.mass_kg,
                crr=assumed.crr,
                headwind_mps=assumed.wind_factor * step_headwind,
                temperature_c=temperature,
                profile=profile,
            ).cda_m2
        except ValueError:
            continue
    return Ride(
        athlete=candidate.athlete,
        segments=segments,
        recorded=recorded,
        full_headwind_mps=headwind_mps(
            sample.wind_speed_mps, sample.wind_from_deg, segments.heading_deg, height_factor=1.0
        ),
        temperature_c=temperature,
        powerless_m=longest_powerless_m(segments, recorded),
        cda_m2=estimates,
    )


def replay(ride: Ride, assumed: Assumptions, cda_m2: float) -> Replay:
    simulation = simulate(
        ride.segments,
        ride.recorded.power_w,
        Rider(mass_kg=assumed.mass_kg, cda_m2=cda_m2, crr=assumed.crr),
        headwind_mps=assumed.wind_factor * ride.full_headwind_mps,
        temperature_c=ride.temperature_c,
    )
    grade, complete = ride.segments.grade, ride.recorded.complete
    classes = [complete & (grade >= low) & (grade < high) for low, high in GRADE_CLASSES.values()]
    return Replay(
        error=time_error(simulation, ride.recorded),
        simulated_s=[float(simulation.time_s[c].sum()) for c in classes],
        actual_s=[float(ride.recorded.moving_time_s[c].sum()) for c in classes],
    )


def error_cells(errors: Sequence[float]) -> str:
    absolute = np.abs(errors)
    return (
        f"{np.median(errors):+.1%} | {np.median(absolute):.1%} "
        f"| {np.quantile(absolute, 0.9):.1%} | {np.mean(absolute < TARGET):.0%}"
    )


def by_athlete(rides: Iterable[Ride]) -> dict[str, list[Ride]]:
    groups: dict[str, list[Ride]] = {athlete: [] for athlete in ATHLETES}
    for ride in rides:
        groups[ride.athlete].append(ride)
    return groups


def evaluate(pool: ProcessPoolExecutor, calibration: list[Ride], test: list[Ride]) -> str:
    """Calibrate, replay and render the report."""
    kept = by_athlete(r for r in calibration if r.powerless_m <= MAX_POWERLESS_M)
    kept_test = by_athlete(r for r in test if r.powerless_m <= MAX_POWERLESS_M)
    opened, opened_test = by_athlete(calibration), by_athlete(test)
    estimates = {
        (athlete, assumed): [r.cda_m2[assumed] for r in kept[athlete] if assumed in r.cda_m2]
        for athlete in ATHLETES
        for assumed in VARIANTS.values()
    }
    cda = {key: statistics.median(values) for key, values in estimates.items()}

    def replay_all(rides: list[Ride], athlete: str, assumed: Assumptions) -> list[Replay]:
        run = partial(replay, assumed=assumed, cda_m2=cda[athlete, assumed])
        return list(pool.map(run, rides, chunksize=8))

    lines = [
        "# M2 results: simulated time against real rides",
        "",
        "Generated by `scripts/physics_report.py --test`, which describes the protocol.",
        "Aggregated values only: the dataset is for research purposes and its routes must not",
        "be published.",
        "",
        "Sources: I. Fister Jr., S. Rauter, D. Fister, I. Fister, *A collection of sport",
        "activity datasets with an emphasis on powermeter data*, technical report, University",
        "of Maribor, 2017. Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY",
        "4.0), based on ERA5 from the Copernicus Climate Change Service.",
        "",
        "Each ride is replayed with its measured power, and the simulated time is compared with",
        "the real moving time. A negative error means that the simulation is too fast. The mass",
        "(80 kg with the bike) and the Crr (0.005) are assumed, the CdA is estimated.",
        "",
        "## Rides",
        "",
        "Rides with more than 1 km in a row without power outside descents are left out.",
        "",
        "| Athlete | Calibration rides | left out | Test rides | left out |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for athlete in ATHLETES:
        n, n_test = len(kept[athlete]), len(kept_test[athlete])
        lines.append(
            f"| {athlete} | {n} | {len(opened[athlete]) - n} "
            f"| {n_test} | {len(opened_test[athlete]) - n_test} |"
        )

    lines += [
        "",
        "## Estimated CdA",
        "",
        "Chung's method on each calibration ride, then the median.",
        "",
        "| Athlete | Rides used | Median CdA (m²) | Middle half of the rides |",
        "| --- | ---: | ---: | ---: |",
    ]
    for athlete in ATHLETES:
        values = estimates[athlete, MAIN]
        low, high = np.quantile(values, [0.25, 0.75])
        lines.append(
            f"| {athlete} | {len(values)} | {cda[athlete, MAIN]:.3f} | {low:.3f} to {high:.3f} |"
        )

    header = [
        "| Athlete | Wind | Median error | Median absolute error | 90th pct. absolute error "
        "| Within 5% |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    if test:
        test_errors = {
            (athlete, assumed): [r.error for r in replay_all(kept_test[athlete], athlete, assumed)]
            for athlete in ATHLETES
            for assumed in (MAIN, NO_WIND)
        }
        passed = meets_target({athlete: test_errors[athlete, MAIN] for athlete in ATHLETES})
        lines += [
            "",
            "## Time error on the test rides",
            "",
            "The most recent 30% of the rides, never used for the calibration.",
            "",
            *header,
        ]
        for athlete in ATHLETES:
            for label, assumed in (("yes", MAIN), ("ignored", NO_WIND)):
                lines.append(
                    f"| {athlete} | {label} | {error_cells(test_errors[athlete, assumed])} |"
                )
        lines += [
            "",
            f"**Verdict: the target {'is met' if passed else 'is not met'}** (median absolute "
            f"error below {TARGET:.0%} for each athlete, with wind).",
        ]

    replays = {
        (athlete, assumed): replay_all(kept[athlete], athlete, assumed)
        for athlete in ATHLETES
        for assumed in VARIANTS.values()
    }
    lines += ["", "## Time error on the calibration rides", "", *header]
    for athlete in ATHLETES:
        for label, assumed in (("yes", MAIN), ("ignored", NO_WIND)):
            errors = [r.error for r in replays[athlete, assumed]]
            lines.append(f"| {athlete} | {label} | {error_cells(errors)} |")

    lines += [
        "",
        "## Sensitivity to the assumptions",
        "",
        "Calibration rides only. The CdA is estimated again for each line, and absorbs most of",
        "the change.",
        "",
        "| Assumption | " + " | ".join(f"Athlete {a}: CdA | error" for a in ATHLETES) + " |",
        "| --- |" + " ---: | ---: |" * len(ATHLETES),
    ]
    for label, assumed in VARIANTS.items():
        cells = [
            f"{cda[a, assumed]:.3f} | "
            f"{statistics.median(abs(r.error) for r in replays[a, assumed]):.1%}"
            for a in ATHLETES
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Where the time error comes from",
        "",
        "Calibration rides only, all rides of an athlete added up.",
        "",
        "| Slope | " + " | ".join(f"Athlete {a}: share of time | error" for a in ATHLETES) + " |",
        "| --- |" + " ---: | ---: |" * len(ATHLETES),
    ]
    totals = {
        a: (
            np.sum([r.simulated_s for r in replays[a, MAIN]], axis=0),
            np.sum([r.actual_s for r in replays[a, MAIN]], axis=0),
        )
        for a in ATHLETES
    }
    for index, label in enumerate(GRADE_CLASSES):
        cells = [
            f"{actual[index] / actual.sum():.0%} | {simulated[index] / actual[index] - 1:+.1%}"
            for simulated, actual in totals.values()
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Limits",
        "",
        "- The mass, the position and the bike of the athletes are unknown.",
        "- Riding behind others saves power. It cannot be detected in the files, so such rides",
        "  are included and look too fast for their power.",
        "- Braking and bends are not modelled, apart from a 65 km/h cap in descents.",
        "- Smoothing the elevation and averaging the power over 100 m shave the hills off. On a",
        "  very hilly simulated ride, this alone makes the replay about 1% too fast.",
        "- The wind is an hourly average over about 25 km, taken at a single place per ride.",
        "- An early prototype, written before this protocol, was tried on a sample that included",
        "  recent rides. No setting was chosen from it, but the test is not entirely blind.",
        "- Two athletes, both trained: the results may not hold for other riders.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", action="store_true", help="open the test rides, write report")
    args = parser.parse_args()
    if not ARCHIVE.exists() or not WEATHER.exists():
        print("Run data/download_fister.py and data/download_weather.py first.", file=sys.stderr)
        return 1

    started = time.monotonic()
    with zipfile.ZipFile(ARCHIVE) as archive:
        members = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".tcx") and PurePosixPath(name).parent.name in ATHLETES
        ]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        candidates = [c for c in pool.map(select, members, chunksize=16) if c is not None]
        calibration, test = rides_to_open(candidates, include_test=args.test)
        variants = list(VARIANTS.values())
        rides = list(pool.map(partial(prepare, variants=variants), calibration, chunksize=4))
        test_rides = list(pool.map(partial(prepare, variants=()), test, chunksize=4))
        report = evaluate(pool, rides, test_rides)
    print(f"Done in {time.monotonic() - started:.0f} s", file=sys.stderr)
    if args.test:
        OUTPUT.write_text(report, encoding="utf-8")
        print(f"Wrote {OUTPUT}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
