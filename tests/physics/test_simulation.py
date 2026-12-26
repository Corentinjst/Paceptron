"""Simulated rides checked against hand-computed times and speeds."""

import math

import numpy as np
import pytest

from paceptron.ingestion.segmentation import Segments
from paceptron.physics.forces import Rider, steady_speed_mps
from paceptron.physics.simulation import simulate

RIDER = Rider(mass_kg=80.0, cda_m2=0.32)
RHO = 1.225


def route(grades: list[float], length_m: float = 100.0) -> Segments:
    bounds = np.arange(len(grades) + 1, dtype=np.float64) * length_m
    elevation = np.concatenate([[0.0], np.cumsum(np.array(grades) * length_m)])
    return Segments(
        start_m=bounds[:-1],
        end_m=bounds[1:],
        start_elevation_m=elevation[:-1],
        end_elevation_m=elevation[1:],
        heading_deg=np.zeros(len(grades)),
    )


def test_flat_at_steady_speed() -> None:
    # 241 W hold 10 m/s (see test_forces): 1 km takes 100 s.
    result = simulate(route([0.0] * 10), 241.0, RIDER, air_density=RHO, initial_speed_mps=10.0)
    assert result.total_time_s == pytest.approx(100.0, abs=0.05)
    assert result.speed_mps == pytest.approx(np.full(10, 10.0), abs=0.01)


def test_long_steep_climb_takes_the_lifting_time() -> None:
    # 80 kg raised by 500 m is 392 kJ: 1307.6 s at 300 W without losses.
    rider = Rider(mass_kg=80.0, cda_m2=0.0, crr=0.0, drivetrain_efficiency=1.0)
    start = steady_speed_mps(rider, 300.0, grade=0.10)
    result = simulate(route([0.10] * 50), 300.0, rider, initial_speed_mps=start)
    assert result.total_time_s == pytest.approx(80.0 * 9.80665 * 500.0 / 300.0, rel=1e-4)


def test_coasting_turns_height_into_speed() -> None:
    # Without losses, 5 m of descent give sqrt(2 g h) = 9.9 m/s.
    rider = Rider(mass_kg=80.0, cda_m2=0.0, crr=0.0)
    result = simulate(route([-0.05]), 0.0, rider)
    assert result.end_speed_mps[-1] == pytest.approx(math.sqrt(2 * 9.80665 * 5.0), rel=1e-3)


def test_standing_start_is_slower_than_a_flying_start() -> None:
    standing = simulate(route([0.0] * 10), 200.0, RIDER)
    flying = simulate(route([0.0] * 10), 200.0, RIDER, initial_speed_mps=9.0)
    assert standing.total_time_s > flying.total_time_s
    assert standing.end_speed_mps[-1] == pytest.approx(flying.end_speed_mps[-1], rel=0.01)


def test_momentum_carries_into_a_climb() -> None:
    result = simulate(route([0.0] * 10 + [0.06] * 10), 200.0, RIDER)
    steady = steady_speed_mps(RIDER, 200.0, grade=0.06, air_density=RHO)
    assert result.speed_mps[10] > 1.2 * steady
    assert result.end_speed_mps[-1] == pytest.approx(steady, rel=0.01)


def test_headwind_costs_more_than_a_tailwind_saves() -> None:
    there_and_back = route([0.0] * 100)
    wind = np.repeat([4.0, -4.0], 50)
    windy = simulate(there_and_back, 200.0, RIDER, headwind_mps=wind)
    calm = simulate(there_and_back, 200.0, RIDER)
    assert windy.time_s[:50].sum() > calm.time_s[:50].sum() > 0
    assert windy.time_s[50:].sum() < calm.time_s[50:].sum()
    assert windy.total_time_s > calm.total_time_s


def test_speed_is_capped_in_descents() -> None:
    result = simulate(route([-0.12] * 20), 100.0, RIDER, max_speed_mps=15.0)
    assert result.end_speed_mps.max() == pytest.approx(15.0)


def test_too_steep_for_the_power_is_flagged_as_walking() -> None:
    result = simulate(route([0.0, 0.25, 0.25, 0.25]), 50.0, RIDER)
    assert result.walking.tolist()[0] is False
    assert result.walking[-1]
    assert np.isfinite(result.total_time_s)


def test_result_does_not_depend_on_the_step() -> None:
    hilly = route([0.0, 0.05, -0.05, 0.08, -0.03] * 10)
    default = simulate(hilly, 220.0, RIDER).total_time_s
    fine = simulate(hilly, 220.0, RIDER, step_m=0.25).total_time_s
    assert default == pytest.approx(fine, rel=0.003)


@pytest.mark.parametrize("power", [-1.0, math.nan, np.array([200.0, 200.0])])
def test_invalid_power_is_rejected(power: float) -> None:
    with pytest.raises(ValueError, match="power_w"):
        simulate(route([0.0] * 3), power, RIDER)
