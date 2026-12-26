"""CdA estimation on rides made by our own simulator, whose CdA is therefore known.

These tests show that the estimation is consistent with the simulation, not that the
physics matches real rides.
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from paceptron.ingestion.track import Track
from paceptron.physics.chung import estimate_cda

RideFactory = Callable[..., Track]

LENGTH_M = 20_000.0  # length of the rides of the make_ride fixture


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
