from collections.abc import Callable

import numpy as np
import pytest

from paceptron.ingestion.geo import FloatArray
from paceptron.ingestion.smoothing import (
    elevation_gain_m,
    resample_by_distance,
    smooth_elevation,
)
from paceptron.ingestion.track import Track

TrackFactory = Callable[[FloatArray, FloatArray], Track]


def test_gain_sums_only_the_rises() -> None:
    # +10, -5, +3, -8: rises add up to 13 m.
    assert elevation_gain_m(np.array([100.0, 110.0, 105.0, 108.0, 100.0])) == 13.0


def test_resampling_gives_a_regular_grid_ending_at_the_last_point() -> None:
    distance = np.array([0.0, 3.0, 20.0, 52.0])
    elevation = np.array([0.0, 3.0, 20.0, 52.0])
    grid, resampled = resample_by_distance(distance, elevation, step_m=5.0)
    assert grid[0] == 0.0
    assert grid[-1] == 52.0
    np.testing.assert_allclose(np.diff(grid), 5.2)
    # Elevation equals distance here, so linear interpolation must reproduce the grid.
    np.testing.assert_allclose(resampled, grid)


def test_flat_route_has_no_gain(northbound_track: TrackFactory) -> None:
    distance = np.arange(0.0, 2000.0, 7.0)
    profile = smooth_elevation(northbound_track(distance, np.full_like(distance, 250.0)))
    assert profile.gain_m == pytest.approx(0.0, abs=1e-9)


def test_constant_grade_climb_keeps_its_gain(northbound_track: TrackFactory) -> None:
    # 5% over 2 km: exactly 100 m of climbing.
    distance = np.arange(0.0, 2001.0, 8.0)
    track = northbound_track(distance, 300.0 + 0.05 * distance)
    profile = smooth_elevation(track)
    assert profile.gain_m == pytest.approx(100.0, rel=0.10)
    # Away from the ends, smoothing a straight line leaves it unchanged.
    middle = (profile.distance_m > 300) & (profile.distance_m < 1700)
    np.testing.assert_allclose(
        profile.elevation_m[middle], 300.0 + 0.05 * profile.distance_m[middle], atol=0.01
    )


def test_noisy_rolling_profile_gain_is_within_10_percent() -> None:
    """A rolling road with GPS-like noise: raw gain is far off, smoothed gain is close."""
    rng = np.random.default_rng(seed=0)
    distance = np.arange(0.0, 20_000.0, 7.0)  # one point per second at about 25 km/h
    # Ten 2 km waves of 40 m amplitude, starting and ending at mid-height while climbing:
    # 40 m up to the first crest, then 9 full climbs of 80 m, then 40 m up at the end.
    true_elevation = 400.0 + 40.0 * np.sin(2 * np.pi * distance / 2000.0)
    true_gain = elevation_gain_m(true_elevation)
    assert true_gain == pytest.approx(800.0, rel=0.01)
    noisy = true_elevation + rng.normal(0.0, 2.0, size=distance.size)
    track = Track(
        latitude_deg=45.0 + distance / 111_195.0,
        longitude_deg=np.full_like(distance, 6.0),
        elevation_m=noisy,
    )

    raw_gain = elevation_gain_m(noisy)
    smoothed_gain = smooth_elevation(track).gain_m

    assert raw_gain > 1.5 * true_gain
    assert smoothed_gain == pytest.approx(true_gain, rel=0.10)


def test_zero_sigma_only_resamples(northbound_track: TrackFactory) -> None:
    distance = np.array([0.0, 10.0, 20.0])
    track = northbound_track(distance, np.array([100.0, 110.0, 100.0]))
    profile = smooth_elevation(track, step_m=10.0, sigma_m=0.0)
    np.testing.assert_allclose(profile.elevation_m, [100.0, 110.0, 100.0], atol=1e-6)
