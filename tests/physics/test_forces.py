"""Hand-computed cases for the force balance, before any simulation over a route."""

import math

import numpy as np
import pytest

from paceptron.physics.air import air_density_kg_m3
from paceptron.physics.forces import Rider, crank_power_w, steady_speed_mps

RIDER = Rider(mass_kg=80.0, cda_m2=0.32, crr=0.005, drivetrain_efficiency=0.976)
RHO = 1.225


def test_power_on_the_flat_without_wind() -> None:
    # Drag 0.5 x 1.225 x 0.32 x 10^2 = 19.6 N, rolling 80 x 9.80665 x 0.005 = 3.92 N.
    # (19.6 + 3.92) N x 10 m/s / 0.976 = 241 W.
    assert crank_power_w(RIDER, 10.0, air_density=RHO) == pytest.approx(241.0, abs=0.1)


def test_power_includes_acceleration() -> None:
    # Accelerating 80 kg at 0.1 m/s2 takes 8 N more: 8 x 10 / 0.976 = 82 W.
    extra = crank_power_w(RIDER, 10.0, acceleration_mps2=0.1, air_density=RHO) - crank_power_w(
        RIDER, 10.0, air_density=RHO
    )
    assert extra == pytest.approx(82.0, abs=0.1)


def test_steep_climb_is_weight_times_vertical_speed() -> None:
    # Without drag, rolling and drivetrain losses, 784.5 W lift 80 kg by exactly 1 m/s.
    rider = Rider(mass_kg=80.0, cda_m2=0.0, crr=0.0, drivetrain_efficiency=1.0)
    speed = steady_speed_mps(rider, 80.0 * 9.80665, grade=0.10)
    assert speed * math.sin(math.atan(0.10)) == pytest.approx(1.0)


@pytest.mark.parametrize("grade", [-0.03, 0.0, 0.05, 0.15])
@pytest.mark.parametrize("headwind", [-5.0, 0.0, 5.0])
def test_steady_speed_inverts_crank_power(grade: float, headwind: float) -> None:
    speed = steady_speed_mps(RIDER, 200.0, grade=grade, headwind_mps=headwind, air_density=RHO)
    power = crank_power_w(RIDER, speed, grade=grade, headwind_mps=headwind, air_density=RHO)
    assert power == pytest.approx(200.0, abs=1e-3)


def test_coasting_reaches_the_terminal_speed() -> None:
    # Weight component minus rolling resistance equals drag at the terminal speed.
    theta = math.atan(0.05)
    pull = 80.0 * 9.80665 * (math.sin(theta) - 0.005 * math.cos(theta))
    expected = math.sqrt(pull / (0.5 * RHO * 0.32))
    assert steady_speed_mps(RIDER, 0.0, grade=-0.05, air_density=RHO) == pytest.approx(expected)


def test_no_power_on_the_flat_does_not_move() -> None:
    assert steady_speed_mps(RIDER, 0.0) == pytest.approx(0.0, abs=1e-3)


def test_wind_changes_speed_in_the_right_direction() -> None:
    head, calm, tail = (steady_speed_mps(RIDER, 200.0, headwind_mps=w) for w in (3.0, 0.0, -3.0))
    assert head < calm < tail


@pytest.mark.parametrize(
    "values",
    [
        {"mass_kg": 0.0, "cda_m2": 0.3},
        {"mass_kg": 80.0, "cda_m2": -0.1},
        {"mass_kg": 80.0, "cda_m2": 0.3, "crr": -0.001},
        {"mass_kg": 80.0, "cda_m2": 0.3, "drivetrain_efficiency": 1.1},
        {"mass_kg": math.nan, "cda_m2": 0.3},
    ],
)
def test_impossible_riders_are_rejected(values: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Rider(**values)


def test_air_density() -> None:
    assert air_density_kg_m3(0.0, 15.0) == pytest.approx(1.225, abs=0.001)
    # Standard atmosphere at 2000 m: 2 C and 1.007 kg/m3.
    assert air_density_kg_m3(2000.0, 2.0) == pytest.approx(1.007, abs=0.002)
    assert air_density_kg_m3(0.0, 30.0) < air_density_kg_m3(0.0, 10.0)


def test_air_density_accepts_an_array() -> None:
    densities = air_density_kg_m3(np.array([0.0, 2000.0]), 15.0)
    assert densities.tolist() == pytest.approx(
        [air_density_kg_m3(0.0, 15.0), air_density_kg_m3(2000.0, 15.0)]
    )
