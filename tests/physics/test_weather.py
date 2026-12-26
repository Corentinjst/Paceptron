from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from paceptron.ingestion.track import Track
from paceptron.physics.chung import estimate_cda
from paceptron.physics.weather import WeatherSeries, headwind_mps, track_headwind_mps

RideFactory = Callable[..., Track]


def series(speeds: list[float], directions: list[float]) -> WeatherSeries:
    """Hourly weather from 2026-06-01 08:00 UTC, when the make_ride rides start."""
    n = len(speeds)
    return WeatherSeries(
        time=np.datetime64("2026-06-01T08:00", "ms") + np.arange(n) * np.timedelta64(1, "h"),
        wind_speed_mps=np.array(speeds),
        wind_from_deg=np.array(directions),
        temperature_c=np.linspace(10.0, 20.0, n),
    )


def test_wind_is_projected_on_the_direction_of_travel() -> None:
    # A 6 m/s north wind, halved at rider height, riding north, south, east and north-east.
    headings = np.array([0.0, 180.0, 90.0, 45.0])
    expected = [3.0, -3.0, 0.0, 3.0 * np.sqrt(0.5)]
    assert headwind_mps(6.0, 0.0, headings) == pytest.approx(expected, abs=1e-9)


def test_wind_is_interpolated_as_a_vector() -> None:
    middle = np.array(["2026-06-01T08:30"], dtype="datetime64[ms]")
    sample = series([5.0, 5.0], [350.0, 10.0]).at(middle)
    assert np.cos(np.radians(sample.wind_from_deg[0])) == pytest.approx(1.0)
    assert sample.wind_speed_mps[0] == pytest.approx(5.0, rel=0.02)
    assert sample.temperature_c[0] == pytest.approx(15.0)


def test_known_wind_gives_back_the_cda(make_ride: RideFactory) -> None:
    track = make_ride(0.32, headwind_mps=3.0)
    headwind = track_headwind_mps(track, series([6.0, 6.0, 6.0], [0.0, 0.0, 0.0]))
    assert headwind == pytest.approx(np.full(track.n_points - 1, 3.0), abs=1e-6)
    estimate = estimate_cda(track, mass_kg=80.0, headwind_mps=headwind)
    assert estimate.cda_m2 == pytest.approx(0.32, rel=0.02)


def test_steps_without_a_timestamp_have_no_wind(make_ride: RideFactory) -> None:
    track = make_ride(0.32)
    assert track.time is not None
    time = track.time.copy()
    time[10] = np.datetime64("NaT", "ms")
    track = replace(track, time=time)
    headwind = track_headwind_mps(track, series([6.0] * 3, [0.0] * 3))
    assert np.flatnonzero(np.isnan(headwind)).tolist() == [9]
    assert estimate_cda(track, mass_kg=80.0, headwind_mps=headwind).cda_m2 > 0


def test_repeated_timestamps_are_accepted(make_ride: RideFactory) -> None:
    # Devices often record two points in the same second, for example at a lap change.
    track = make_ride(0.32)
    assert track.time is not None
    time = track.time.copy()
    time[10] = time[9]
    headwind = track_headwind_mps(replace(track, time=time), series([6.0] * 3, [0.0] * 3))
    assert headwind == pytest.approx(np.full(track.n_points - 1, 3.0), abs=1e-6)


def test_unusable_weather_is_rejected(make_ride: RideFactory) -> None:
    track = make_ride(0.32)
    with pytest.raises(ValueError, match="timestamps"):
        track_headwind_mps(replace(track, time=None), series([6.0], [0.0]))
    with pytest.raises(ValueError, match="does not include"):
        track_headwind_mps(track, series([6.0], [0.0]))
    with pytest.raises(ValueError, match="missing values"):
        series([6.0, np.nan], [0.0, 0.0])
    with pytest.raises(ValueError, match="empty"):
        series([], [])
    with pytest.raises(ValueError, match="expected 2"):
        series([6.0, 6.0], [0.0])
    with pytest.raises(ValueError, match="increasing"):
        good = series([6.0, 6.0], [0.0, 0.0])
        replace(good, time=good.time[::-1])
