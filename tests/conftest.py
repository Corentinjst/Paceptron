from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from garmin_fit_sdk import Encoder
from garmin_fit_sdk.profile import Profile

from paceptron.ingestion.geo import EARTH_RADIUS_M, FloatArray
from paceptron.ingestion.track import Track

FIXTURES_DIR = Path(__file__).parent / "fixtures"
METRES_PER_DEGREE = 2 * np.pi * EARTH_RADIUS_M / 360

FitRecord = dict[str, Any]
FitWriter = Callable[[list[FitRecord]], Path]
TrackFactory = Callable[[FloatArray, FloatArray], Track]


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
