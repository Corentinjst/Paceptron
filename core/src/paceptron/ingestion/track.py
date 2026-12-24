"""The internal representation of a ride or route, shared by every file format.

Readers turn a file into a list of `TrackPoint` (one per recorded point, any field may be
missing), then `Track.from_points` cleans them into a `Track`: aligned NumPy arrays with
one entry per point. Cleaning rules:

- points without a valid GPS position are dropped (for example when the GPS signal is
  lost); at least two located points, at least 1 m apart overall, are required;
- a few missing elevations are filled by linear interpolation along the distance; a file
  with fewer than two elevations is rejected;
- optional channels (time, power, heart rate, device distance) are kept with NaN / NaT for
  missing values, or set to None when the file has none at all.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property

import numpy as np
import numpy.typing as npt
import pandas as pd

from paceptron.ingestion.errors import EmptyTrackError, MissingElevationError
from paceptron.ingestion.geo import FloatArray, cumulative_distance_m

TimeArray = npt.NDArray[np.datetime64]


@dataclass(frozen=True, slots=True)
class TrackPoint:
    """One point as read from a file, before cleaning. Any field may be missing."""

    latitude_deg: float | None
    longitude_deg: float | None
    elevation_m: float | None = None
    time: datetime | None = None
    power_w: float | None = None
    heart_rate_bpm: float | None = None
    device_distance_m: float | None = None
    """Cumulative distance computed by the recording device, when the file provides it."""


@dataclass(frozen=True, eq=False)
class Track:
    """A cleaned ride or route: one array entry per point, all arrays the same length.

    `time` is in UTC. `power_w`, `heart_rate_bpm` and `device_distance_m` are measured
    values from the file (NaN where a point has none); they are never estimated here.
    """

    latitude_deg: FloatArray
    longitude_deg: FloatArray
    elevation_m: FloatArray
    time: TimeArray | None = None
    power_w: FloatArray | None = None
    heart_rate_bpm: FloatArray | None = None
    device_distance_m: FloatArray | None = None

    def __post_init__(self) -> None:
        n = len(self.latitude_deg)
        for name in ("longitude_deg", "elevation_m", *_OPTIONAL_CHANNELS):
            values = getattr(self, name)
            if values is not None and len(values) != n:
                raise ValueError(f"{name} has {len(values)} values, expected {n}")

    @property
    def n_points(self) -> int:
        return len(self.latitude_deg)

    @cached_property
    def distance_m(self) -> FloatArray:
        """Distance from the start to each point, computed from the GPS positions."""
        return cumulative_distance_m(self.latitude_deg, self.longitude_deg)

    @property
    def total_distance_m(self) -> float:
        return float(self.distance_m[-1])

    def to_dataframe(self) -> pd.DataFrame:
        """One row per point, for analysis and plotting."""
        columns: dict[str, npt.NDArray[np.generic]] = {
            "latitude_deg": self.latitude_deg,
            "longitude_deg": self.longitude_deg,
            "elevation_m": self.elevation_m,
            "distance_m": self.distance_m,
        }
        for name in _OPTIONAL_CHANNELS:
            values = getattr(self, name)
            if values is not None:
                columns[name] = values
        return pd.DataFrame(columns)

    @classmethod
    def from_points(cls, points: Sequence[TrackPoint], source: str) -> "Track":
        """Clean raw points into a Track. `source` is the file name used in error messages."""
        if not points:
            raise EmptyTrackError(
                f"{source} contains no track points. "
                "Export the activity or route again with its GPS track included."
            )
        located = [p for p in points if _has_valid_position(p)]
        if len(located) < 2:
            raise EmptyTrackError(
                f"{source} has {len(located)} point(s) with a GPS position, "
                "but at least 2 are needed. "
                "Indoor activities recorded without GPS cannot be used."
            )

        latitude = np.array([p.latitude_deg for p in located], dtype=np.float64)
        longitude = np.array([p.longitude_deg for p in located], dtype=np.float64)
        distance = cumulative_distance_m(latitude, longitude)
        if distance[-1] < 1.0:
            raise EmptyTrackError(
                f"{source} does not move: all its points are at the same position. "
                "Use a file of a ride or route with a GPS track."
            )
        elevation = _fill_elevation(
            _to_float_array([p.elevation_m for p in located]), distance, source
        )
        return cls(
            latitude_deg=latitude,
            longitude_deg=longitude,
            elevation_m=elevation,
            time=_time_channel([p.time for p in located]),
            power_w=_float_channel([p.power_w for p in located]),
            heart_rate_bpm=_float_channel([p.heart_rate_bpm for p in located]),
            device_distance_m=_float_channel([p.device_distance_m for p in located]),
        )


_OPTIONAL_CHANNELS = ("time", "power_w", "heart_rate_bpm", "device_distance_m")


def _has_valid_position(point: TrackPoint) -> bool:
    lat, lon = point.latitude_deg, point.longitude_deg
    return (
        lat is not None
        and lon is not None
        and np.isfinite(lat)
        and np.isfinite(lon)
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )


def _to_float_array(values: list[float | None]) -> FloatArray:
    return np.array([np.nan if v is None else v for v in values], dtype=np.float64)


def _float_channel(values: list[float | None]) -> FloatArray | None:
    if all(v is None for v in values):
        return None
    return _to_float_array(values)


def _fill_elevation(elevation: FloatArray, distance_m: FloatArray, source: str) -> FloatArray:
    known = np.isfinite(elevation)
    if known.sum() < 2:
        raise MissingElevationError(
            f"{source} has no elevation data. "
            "Use a file recorded with elevation, or add elevation to the route "
            "with a route planner before importing it."
        )
    if known.all():
        return elevation
    filled: FloatArray = np.interp(distance_m, distance_m[known], elevation[known])
    return filled


def _time_channel(values: list[datetime | None]) -> TimeArray | None:
    if all(v is None for v in values):
        return None
    moments = [np.datetime64("NaT") if v is None else _to_utc64(v) for v in values]
    return np.array(moments, dtype="datetime64[ms]")


def _to_utc64(moment: datetime) -> np.datetime64:
    """Timestamps without a time zone are assumed to be UTC, as GPX, TCX and FIT specify."""
    if moment.tzinfo is not None:
        moment = moment.astimezone(UTC).replace(tzinfo=None)
    return np.datetime64(moment, "ms")
