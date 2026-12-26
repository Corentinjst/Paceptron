"""Download the historical weather around the Fister road rides, from Open-Meteo.

The rides of athletes 2 and 3 are read from data/raw/Sport5.zip to find where and when
weather is needed. The dataset forbids revealing the athletes' locations, so the requests
are deliberately vague: whole years, on a 0.25 degree grid (about 25 km, the resolution of
the ERA5 reanalysis). Exact positions and ride dates never leave this computer, and
only counts are printed.

The result is one CSV file per grid cell and year in data/raw/weather/ (never committed),
with hourly UTC values. Files already there are kept, so the script can be run again after an
interruption. It waits between requests to stay below the free limits (5,000 calls per hour;
a year counts as about 26 calls).

Weather data by Open-Meteo.com (CC BY 4.0, non-commercial use of the free API), based on
ERA5 from the Copernicus Climate Change Service.

Usage: uv run python data/download_weather.py [--max-requests N]
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import numpy as np

from paceptron.ingestion.coverage import channel_coverage
from paceptron.ingestion.errors import IngestionError
from paceptron.ingestion.tcx import parse_tcx
from paceptron.ingestion.track import Track

URL = "https://archive-api.open-meteo.com/v1/archive"
RAW = Path(__file__).resolve().parent / "raw"
ARCHIVE = RAW / "Sport5.zip"
DESTINATION = RAW / "weather"

ATHLETES = {"2", "3"}
MIN_DISTANCE_M = 20_000.0
CELLS_PER_DEGREE = 4
SECONDS_BETWEEN_REQUESTS = 3.0
TIMEOUT_S = 60.0
ATTEMPTS = 3
SECONDS_BEFORE_RETRY = 15.0

# Column in our files -> (variable, unit) in the Open-Meteo answer.
COLUMNS = {
    "wind_speed_mps": ("wind_speed_10m", "m/s"),
    "wind_from_deg": ("wind_direction_10m", "°"),
    "temperature_c": ("temperature_2m", "°C"),
}


class Need(NamedTuple):
    """A grid cell and a year whose weather is needed."""

    latitude: float
    longitude: float
    year: int


def need_for(latitude_deg: float, longitude_deg: float, year: int) -> Need:
    """Round a position to the centre of its grid cell."""
    return Need(
        round(latitude_deg * CELLS_PER_DEGREE) / CELLS_PER_DEGREE,
        round(longitude_deg * CELLS_PER_DEGREE) / CELLS_PER_DEGREE,
        year,
    )


def file_name(need: Need) -> str:
    return f"{need.latitude:.2f}_{need.longitude:.2f}_{need.year}.csv"


def request_url(need: Need) -> str:
    query = {
        "latitude": f"{need.latitude:.2f}",
        "longitude": f"{need.longitude:.2f}",
        "start_date": f"{need.year}-01-01",
        "end_date": f"{need.year}-12-31",
        "hourly": ",".join(variable for variable, _ in COLUMNS.values()),
        "wind_speed_unit": "ms",
        "timezone": "GMT",
        "models": "era5",
        "cell_selection": "nearest",
    }
    return f"{URL}?{urllib.parse.urlencode(query, safe=',')}"


def to_csv(answer: bytes) -> str:
    """Convert an Open-Meteo answer to CSV, checking units and completeness."""
    content = json.loads(answer)
    if content.get("error"):
        raise ValueError(f"Open-Meteo refused the request: {content.get('reason')}")
    hourly, units = content["hourly"], content["hourly_units"]
    for variable, unit in COLUMNS.values():
        if units[variable] != unit:
            raise ValueError(f"{variable} is in {units[variable]!r}, expected {unit!r}")
        if len(hourly[variable]) != len(hourly["time"]) or None in hourly[variable]:
            raise ValueError(f"{variable} has missing values")
    rows = zip(hourly["time"], *(hourly[v] for v, _ in COLUMNS.values()), strict=True)
    lines = [",".join(["time", *COLUMNS]), *(",".join(map(str, row)) for row in rows)]
    return "\n".join(lines) + "\n"


def fetch(url: str) -> bytes:
    """Read a URL, trying again after a network failure but not after a refusal."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:
                body: bytes = response.read()
                return body
        except urllib.error.HTTPError:
            raise
        except OSError:
            if attempt == ATTEMPTS:
                raise
            time.sleep(SECONDS_BEFORE_RETRY)
    raise AssertionError("unreachable")


def needs_of(member: str) -> set[Need]:
    """Weather needed by one file of the archive; empty if it is not a usable road ride."""
    with zipfile.ZipFile(ARCHIVE) as archive:
        data = archive.read(member)
    try:
        activity = parse_tcx(data, member)
        coverage = channel_coverage(activity.points)
        if activity.sport != "Biking" or not coverage.has_all(
            "position", "elevation", "power", "time"
        ):
            return set()
        track = Track.from_points(activity.points, member)
    except IngestionError:
        return set()
    if track.time is None or track.total_distance_m < MIN_DISTANCE_M:
        return set()
    latitude, longitude = np.median(track.latitude_deg), np.median(track.longitude_deg)
    times = track.time[~np.isnat(track.time)]
    # A ride over New Year's Eve needs both years.
    years = {int(str(moment)[:4]) for moment in (times.min(), times.max())}
    return {need_for(float(latitude), float(longitude), year) for year in years}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-requests", type=int, default=None)
    args = parser.parse_args()
    if not ARCHIVE.exists():
        print(f"{ARCHIVE} not found: run data/download_fister.py first.", file=sys.stderr)
        return 1

    print("Looking for the places and years of the rides...")
    with zipfile.ZipFile(ARCHIVE) as archive:
        members = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".tcx") and PurePosixPath(name).parent.name in ATHLETES
        ]
    with ProcessPoolExecutor() as pool:
        needs = set().union(*pool.map(needs_of, members, chunksize=16))

    DESTINATION.mkdir(parents=True, exist_ok=True)
    missing = [need for need in sorted(needs) if not (DESTINATION / file_name(need)).exists()]
    print(f"{len(needs)} files needed, {len(missing)} to download")
    for index, need in enumerate(missing[: args.max_requests]):
        if index:
            time.sleep(SECONDS_BETWEEN_REQUESTS)
        try:
            content = to_csv(fetch(request_url(need)))
        except urllib.error.HTTPError as error:
            print(f"\nOpen-Meteo answered with an error (HTTP {error.code}).", file=sys.stderr)
            if error.code == 429:
                print("Free limit reached: run the script again in an hour.", file=sys.stderr)
            return 1
        except (OSError, ValueError, KeyError) as error:
            print(f"\nDownload failed: {error}", file=sys.stderr)
            return 1
        partial = DESTINATION / f"{file_name(need)}.part"
        partial.write_text(content, encoding="utf-8")
        partial.rename(DESTINATION / file_name(need))
        print(f"\r{index + 1} / {len(missing)}", end="", flush=True)
    print(f"\nSaved to {DESTINATION}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
