from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from paceptron.ingestion.segmentation import Segments, segment_track
from paceptron.ingestion.smoothing import smooth_elevation
from paceptron.ingestion.track import Track
from paceptron.physics.forces import Rider
from paceptron.physics.replay import (
    RecordedSegments,
    longest_powerless_m,
    record_segments,
    time_error,
)
from paceptron.physics.simulation import simulate

RideFactory = Callable[..., Track]


def replay_error(
    track: Track, cda_m2: float = 0.32, smoothing_m: float = 0.0
) -> tuple[float, RecordedSegments]:
    """The elevation of these rides has no noise, so it is not smoothed by default."""
    segments = segment_track(track, profile=smooth_elevation(track, sigma_m=smoothing_m))
    recorded = record_segments(track, segments)
    rider = Rider(mass_kg=80.0, cda_m2=cda_m2)
    return time_error(
        simulate(segments, recorded.power_w, rider, max_speed_mps=40.0), recorded
    ), recorded


def test_a_simulated_ride_is_replayed_in_the_same_time(make_ride: RideFactory) -> None:
    error, recorded = replay_error(make_ride(0.32))
    assert recorded.complete.all()
    assert abs(error) < 0.005


def test_smoothing_makes_the_replay_slightly_too_fast(make_ride: RideFactory) -> None:
    # Smoothing shaves the hills off: a known bias, about 1% on this very hilly ride.
    error, _ = replay_error(make_ride(0.32), smoothing_m=50.0)
    assert -0.015 < error < -0.005


def test_a_wrong_cda_shows_in_the_time(make_ride: RideFactory) -> None:
    track = make_ride(0.32)
    assert replay_error(track, 0.25)[0] < -0.02
    assert replay_error(track, 0.40)[0] > 0.02


def test_incomplete_segments_do_not_count(make_ride: RideFactory) -> None:
    track = make_ride(0.32)
    assert track.time is not None and track.power_w is not None
    n = track.n_points
    time, power = track.time.copy(), track.power_w.copy()
    time[n // 4 :] += np.timedelta64(600, "s")  # 10 min pause
    power[n // 2 : n // 2 + 60] = np.nan  # sensor dropout
    keep = np.ones(n, dtype=np.bool_)
    keep[3 * n // 4 : 3 * n // 4 + 60] = False  # one minute not recorded
    damaged = Track(
        latitude_deg=track.latitude_deg[keep],
        longitude_deg=track.longitude_deg[keep],
        elevation_m=track.elevation_m[keep],
        time=time[keep],
        power_w=power[keep],
    )
    error, recorded = replay_error(damaged)
    assert 5 < np.count_nonzero(~recorded.complete) < 40
    assert abs(error) < 0.01


def flat_then_descent(powerless: slice) -> tuple[Segments, RecordedSegments]:
    """2 km flat, then 2 km at -5%, in 100 m segments."""
    bounds = np.arange(41, dtype=np.float64) * 100.0
    elevation = np.where(bounds <= 2000, 200.0, 200.0 - 0.05 * (bounds - 2000))
    segments = Segments(
        start_m=bounds[:-1],
        end_m=bounds[1:],
        start_elevation_m=elevation[:-1],
        end_elevation_m=elevation[1:],
        heading_deg=np.zeros(40),
    )
    power = np.full(40, 200.0)
    power[powerless] = 0.0
    return segments, RecordedSegments(power, np.full(40, 10.0), np.ones(40, dtype=np.bool_))


def test_powerless_distance_ignores_descents() -> None:
    assert longest_powerless_m(*flat_then_descent(slice(0, 0))) == 0.0
    assert longest_powerless_m(*flat_then_descent(slice(3, 15))) == pytest.approx(1200.0)
    assert longest_powerless_m(*flat_then_descent(slice(22, 40))) == 0.0


def test_missing_records_count_as_powerless() -> None:
    segments, recorded = flat_then_descent(slice(0, 0))
    complete = recorded.complete.copy()
    complete[:4] = False
    assert longest_powerless_m(segments, replace(recorded, complete=complete)) == 400.0


def test_rides_without_data_are_rejected(make_ride: RideFactory) -> None:
    track = make_ride(0.32)
    segments = segment_track(track)
    with pytest.raises(ValueError, match="no part"):
        record_segments(replace(track, power_w=np.full(track.n_points, np.nan)), segments)
    recorded = record_segments(track, segments)
    simulation = simulate(segments, 200.0, Rider(80.0, 0.32))
    with pytest.raises(ValueError, match="complete"):
        time_error(simulation, replace(recorded, complete=np.zeros_like(recorded.complete)))
