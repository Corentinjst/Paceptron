"""CdA estimation on rides made by our own simulator, whose CdA is therefore known.

These tests show that the estimation is consistent with the simulation, not that the
physics matches real rides.
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from paceptron.ingestion.geo import FloatArray
from paceptron.ingestion.segmentation import Segments
from paceptron.ingestion.track import Track
from paceptron.physics.chung import estimate_cda
from paceptron.physics.forces import Rider
from paceptron.physics.simulation import simulate

TrackFactory = Callable[[FloatArray, FloatArray], Track]
RideFactory = Callable[..., Track]

START = np.datetime64("2026-06-01T08:00:00", "ms")
LENGTH_M = 20_000.0
CELL_M = 10.0


def elevation_at(distance_m: FloatArray) -> FloatArray:
    """Rolling terrain: 20 m high hills every 2 km, up to about 6%."""
    elevation: FloatArray = 200.0 + 20.0 * np.sin(2 * np.pi * distance_m / 2000.0)
    return elevation


@pytest.fixture
def make_ride(northbound_track: TrackFactory) -> RideFactory:
    """Simulate a hilly ride with a known CdA, recorded once per second."""

    def make(cda_m2: float, headwind_mps: float = 0.0, mass_kg: float = 80.0) -> Track:
        bounds = np.arange(0.0, LENGTH_M + CELL_M, CELL_M)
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
            time=START + (seconds * 1000).astype("timedelta64[ms]"),
            power_w=np.interp(distance, bounds[:-1], power),
        )

    return make


@pytest.mark.parametrize("cda", [0.25, 0.32, 0.40])
def test_recovers_a_known_cda(make_ride: RideFactory, cda: float) -> None:
    estimate = estimate_cda(make_ride(cda), mass_kg=80.0)
    assert estimate.cda_m2 == pytest.approx(cda, rel=0.02)
    assert estimate.rmse_m < 1.0
    assert estimate.distance_m == pytest.approx(LENGTH_M, rel=0.01)


def test_known_headwind_is_accounted_for(make_ride: RideFactory) -> None:
    track = make_ride(0.32, headwind_mps=3.0)
    per_step = np.full(track.n_points - 1, 3.0)
    assert estimate_cda(track, mass_kg=80.0, headwind_mps=3.0).cda_m2 == pytest.approx(
        0.32, rel=0.02
    )
    assert estimate_cda(track, mass_kg=80.0, headwind_mps=per_step).cda_m2 == pytest.approx(
        0.32, rel=0.02
    )
    # Ignored, the wind is mistaken for a less aerodynamic rider.
    assert estimate_cda(track, mass_kg=80.0).cda_m2 > 0.40


def test_pauses_gaps_and_missing_power_are_skipped(make_ride: RideFactory) -> None:
    track = make_ride(0.32)
    assert track.time is not None and track.power_w is not None
    n = track.n_points
    time, power = track.time.copy(), track.power_w.copy()
    time[n // 4 :] += np.timedelta64(600, "s")  # 10 min pause
    power[n // 2 : n // 2 + 120] = np.nan  # sensor dropout
    keep = np.ones(n, dtype=np.bool_)
    keep[3 * n // 4 : 3 * n // 4 + 60] = False  # one minute not recorded
    damaged = Track(
        latitude_deg=track.latitude_deg[keep],
        longitude_deg=track.longitude_deg[keep],
        elevation_m=track.elevation_m[keep],
        time=time[keep],
        power_w=power[keep],
    )
    estimate = estimate_cda(damaged, mass_kg=80.0)
    assert estimate.cda_m2 == pytest.approx(0.32, rel=0.03)
    assert 0.85 * LENGTH_M < estimate.distance_m < 0.95 * LENGTH_M


def test_tolerates_sensor_noise(make_ride: RideFactory) -> None:
    track = make_ride(0.32)
    rng = np.random.default_rng(0)
    drift = np.cumsum(rng.normal(0.0, 0.1, track.n_points))
    assert track.power_w is not None
    noisy = replace(
        track,
        latitude_deg=track.latitude_deg + rng.normal(0.0, 0.3, track.n_points) / 111_195.0,
        elevation_m=track.elevation_m + drift - np.linspace(0.0, drift[-1], track.n_points),
        power_w=track.power_w * rng.normal(1.0, 0.05, track.n_points),
    )
    assert estimate_cda(noisy, mass_kg=80.0).cda_m2 == pytest.approx(0.32, rel=0.05)


def test_wrong_assumptions_shift_the_estimate(make_ride: RideFactory) -> None:
    # Only the CdA is estimated: an error on the mass or the Crr ends up in it.
    track = make_ride(0.32)
    reference = estimate_cda(track, mass_kg=80.0).cda_m2
    assert estimate_cda(track, mass_kg=90.0).cda_m2 < reference
    assert estimate_cda(track, mass_kg=80.0, crr=0.004).cda_m2 > reference


def test_unusable_rides_are_rejected(make_ride: RideFactory) -> None:
    track = make_ride(0.32)
    assert track.power_w is not None
    with pytest.raises(ValueError, match="timestamps"):
        estimate_cda(replace(track, time=None), mass_kg=80.0)
    with pytest.raises(ValueError, match="power"):
        estimate_cda(replace(track, power_w=None), mass_kg=80.0)
    with pytest.raises(ValueError, match="usable"):
        estimate_cda(replace(track, power_w=np.full(track.n_points, np.nan)), mass_kg=80.0)
    with pytest.raises(ValueError, match="not physical"):
        estimate_cda(replace(track, power_w=np.zeros(track.n_points)), mass_kg=80.0)
    with pytest.raises(ValueError, match="mass_kg"):
        estimate_cda(track, mass_kg=0.0)
    with pytest.raises(ValueError, match="headwind_mps"):
        estimate_cda(track, mass_kg=80.0, headwind_mps=np.zeros(3))
