from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from garmin_fit_sdk import Encoder
from garmin_fit_sdk.profile import Profile

from paceptron.ingestion.geo import EARTH_RADIUS_M, FloatArray
from paceptron.ingestion.segmentation import Segments
from paceptron.ingestion.track import Track
from paceptron.physics.forces import Rider
from paceptron.physics.simulation import simulate

FIXTURES_DIR = Path(__file__).parent / "fixtures"
METRES_PER_DEGREE = 2 * np.pi * EARTH_RADIUS_M / 360

FitRecord = dict[str, Any]
FitWriter = Callable[[list[FitRecord]], Path]
TrackFactory = Callable[[FloatArray, FloatArray], Track]
RideFactory = Callable[..., Track]

RIDE_START = np.datetime64("2026-06-01T08:00:00", "ms")
RIDE_LENGTH_M = 20_000.0
RIDE_CELL_M = 10.0


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def northbound_track() -> TrackFactory:
    """Build a track heading due north along a meridian, from distances and elevations.

    Along a meridian, the haversine distance is exactly proportional to the latitude, so
    the track's computed distances equal the requested ones.
    """

    def make(distance_m: FloatArray, elevation_m: FloatArray) -> Track:
        return Track(
            latitude_deg=45.0 + distance_m / METRES_PER_DEGREE,
            longitude_deg=np.full_like(distance_m, 6.0),
            elevation_m=elevation_m.astype(np.float64),
        )

    return make


def elevation_at(distance_m: FloatArray) -> FloatArray:
    """Rolling terrain: 20 m high hills every 2 km, up to about 6%."""
    elevation: FloatArray = 200.0 + 20.0 * np.sin(2 * np.pi * distance_m / 2000.0)
    return elevation


@pytest.fixture
def make_ride(northbound_track: TrackFactory) -> RideFactory:
    """Simulate a hilly ride with a known CdA, recorded once per second, heading north."""

    def make(cda_m2: float, headwind_mps: float = 0.0, mass_kg: float = 80.0) -> Track:
        bounds = np.arange(0.0, RIDE_LENGTH_M + RIDE_CELL_M, RIDE_CELL_M)
        heights = elevation_at(bounds)
        power = 200.0 + 60.0 * np.sin(2 * np.pi * bounds[:-1] / 3100.0)
        ride = simulate(
            Segments(
                start_m=bounds[:-1],
                end_m=bounds[1:],
                start_elevation_m=heights[:-1],
                end_elevation_m=heights[1:],
                heading_deg=np.zeros(len(power)),
            ),
            power,
            Rider(mass_kg=mass_kg, cda_m2=cda_m2),
            headwind_mps=headwind_mps,
            max_speed_mps=40.0,  # no braking
        )
        clock = np.concatenate([[0.0], np.cumsum(ride.time_s)])
        seconds = np.arange(0.0, clock[-1])
        distance: FloatArray = np.interp(seconds, clock, bounds)
        return replace(
            northbound_track(distance, elevation_at(distance)),
            time=RIDE_START + (seconds * 1000).astype("timedelta64[ms]"),
            power_w=np.interp(distance, bounds[:-1], power),
        )

    return make


def degrees_to_semicircles(degrees: float) -> int:
    return round(degrees * 2**31 / 180.0)


@pytest.fixture
def write_fit(tmp_path: Path) -> FitWriter:
    """Write a synthetic FIT activity with the given record fields, one record per second.

    Positions are given in degrees under `lat` / `lon` and converted to semicircles.
    """

    def write(records: list[FitRecord]) -> Path:
        mesg_num = Profile["mesg_num"]
        start = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        encoder = Encoder()
        encoder.write_mesg(
            {
                "mesg_num": mesg_num["FILE_ID"],
                "type": "activity",
                "manufacturer": "development",
                "product": 0,
                "serial_number": 1,
                "time_created": start,
            }
        )
        for index, fields in enumerate(records):
            record = {"mesg_num": mesg_num["RECORD"], "timestamp": start + timedelta(seconds=index)}
            for key, value in fields.items():
                if key == "lat":
                    record["position_lat"] = degrees_to_semicircles(value)
                elif key == "lon":
                    record["position_long"] = degrees_to_semicircles(value)
                else:
                    record[key] = value
            encoder.write_mesg(record)
        path = tmp_path / "activity.fit"
        path.write_bytes(encoder.close())
        return path

    return write
