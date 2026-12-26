"""Wind along the road, from a weather series.

Weather services give the wind 10 m above the ground and the direction it comes FROM (0 is a
wind from the north, 90 from the east). What slows a rider down is the part of this wind that
blows against their direction of travel:

    headwind = height factor * wind speed * cos(wind direction - heading)

It is positive for a headwind, negative for a tailwind and zero for a pure crosswind. Near
the ground the wind is slowed down by the terrain, trees and buildings, hence the height
factor. Crosswinds are ignored, although they slightly increase the drag in reality.
"""

from dataclasses import dataclass

import numpy as np

from paceptron.ingestion.geo import FloatArray, initial_bearing_deg
from paceptron.ingestion.track import TimeArray, Track

RIDER_HEIGHT_WIND_FACTOR = 0.5
"""Assumed ratio between the wind at rider height and the wind 10 m above the ground."""


@dataclass(frozen=True, eq=False)
class WeatherSample:
    """Weather at the moments asked to `WeatherSeries.at`, in the same order."""

    wind_speed_mps: FloatArray
    wind_from_deg: FloatArray
    temperature_c: FloatArray


@dataclass(frozen=True, eq=False)
class WeatherSeries:
    """Weather at one place, one array entry per moment, in increasing UTC time."""

    time: TimeArray
    wind_speed_mps: FloatArray
    """Wind speed 10 m above the ground."""
    wind_from_deg: FloatArray
    """Direction the wind comes from, in degrees clockwise from north."""
    temperature_c: FloatArray

    def __post_init__(self) -> None:
        n = len(self.time)
        if n == 0:
            raise ValueError("the weather series is empty")
        for name in ("wind_speed_mps", "wind_from_deg", "temperature_c"):
            values = getattr(self, name)
            if len(values) != n:
                raise ValueError(f"{name} has {len(values)} values, expected {n}")
            if not np.isfinite(values).all():
                raise ValueError(f"{name} has missing values")
        if np.isnat(self.time).any() or (np.diff(self.time) <= np.timedelta64(0, "ms")).any():
            raise ValueError("the weather times must be increasing, without missing values")

    def at(self, time: TimeArray) -> WeatherSample:
        """Weather at other moments, in any order, interpolated between the known ones.

        The wind is interpolated as a vector: halfway between 350 and 10 degrees it comes
        from the north, not from the south.
        """
        if np.isnat(time).any() or (time < self.time[0]).any() or (time > self.time[-1]).any():
            raise ValueError(
                f"the weather covers {self.time[0]} to {self.time[-1]}, "
                "which does not include every requested time"
            )
        x = (time - self.time[0]) / np.timedelta64(1, "s")
        known_x = (self.time - self.time[0]) / np.timedelta64(1, "s")
        angle = np.radians(self.wind_from_deg)
        north = np.interp(x, known_x, self.wind_speed_mps * np.cos(angle))
        east = np.interp(x, known_x, self.wind_speed_mps * np.sin(angle))
        return WeatherSample(
            wind_speed_mps=np.hypot(north, east),
            wind_from_deg=np.degrees(np.arctan2(east, north)) % 360.0,
            temperature_c=np.interp(x, known_x, self.temperature_c),
        )


def headwind_mps(
    wind_speed_mps: float | FloatArray,
    wind_from_deg: float | FloatArray,
    heading_deg: FloatArray,
    height_factor: float = RIDER_HEIGHT_WIND_FACTOR,
) -> FloatArray:
    """Wind against the rider at their height, for each heading; negative for a tailwind."""
    angle = np.radians(np.asarray(wind_from_deg, dtype=np.float64) - heading_deg)
    headwind: FloatArray = height_factor * wind_speed_mps * np.cos(angle)
    return headwind


def track_headwind_mps(
    track: Track, weather: WeatherSeries, height_factor: float = RIDER_HEIGHT_WIND_FACTOR
) -> FloatArray:
    """Headwind on each step between two consecutive points of a recorded ride.

    Steps without a timestamp get NaN: their wind is unknown.
    """
    if track.time is None:
        raise ValueError("the track needs timestamps to be matched with the weather")
    headings = initial_bearing_deg(
        track.latitude_deg[:-1],
        track.longitude_deg[:-1],
        track.latitude_deg[1:],
        track.longitude_deg[1:],
    )
    ends = track.time[1:]
    timed = ~np.isnat(ends)
    headwind = np.full(len(ends), np.nan)
    if timed.any():
        sample = weather.at(ends[timed])
        headwind[timed] = headwind_mps(
            sample.wind_speed_mps, sample.wind_from_deg, headings[timed], height_factor
        )
    return headwind
