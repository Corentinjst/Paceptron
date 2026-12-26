"""Simulate a ride: from a power per segment to a speed and a time per segment.

The rider keeps their momentum from one segment to the next: speed is not recomputed from
scratch at every change of grade. Each segment is cut into small steps, and over each step
of length dx the kinetic energy changes by the work of the forces:

    0.5 * m * (v1^2 - v0^2) = dx * (wheel power / v1 - resisting force at v1)

Evaluating the forces at the end of the step (implicit Euler) keeps the computation stable
at very low speed, where the propulsive force P / v varies sharply.

Two simplifications bound the speed:

- riders brake in descents, so speed never exceeds `max_speed_mps`. Bends are not modelled;
- below walking pace the rider is assumed to walk. These segments are flagged: the power is
  too low for the slope.
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from paceptron.ingestion.geo import FloatArray
from paceptron.ingestion.segmentation import Segments
from paceptron.physics.air import STANDARD_TEMPERATURE_C, air_density_kg_m3
from paceptron.physics.forces import Rider, slope_and_rolling_force_n, solve_speed_mps

DEFAULT_MAX_SPEED_MPS = 65.0 / 3.6
"""Assumed speed at which a rider starts braking in a descent (65 km/h)."""

WALKING_SPEED_MPS = 1.0

STEP_M = 5.0


@dataclass(frozen=True, eq=False)
class Simulation:
    """A simulated ride, one array entry per segment."""

    time_s: FloatArray
    speed_mps: FloatArray
    """Average speed along the road."""
    end_speed_mps: FloatArray
    walking: npt.NDArray[np.bool_]
    """True where the rider had to walk for at least part of the segment."""

    @property
    def total_time_s(self) -> float:
        return float(self.time_s.sum())


def simulate(
    segments: Segments,
    power_w: float | FloatArray,
    rider: Rider,
    *,
    headwind_mps: float | FloatArray = 0.0,
    temperature_c: float = STANDARD_TEMPERATURE_C,
    air_density: float | None = None,
    max_speed_mps: float = DEFAULT_MAX_SPEED_MPS,
    initial_speed_mps: float = 0.0,
    step_m: float = STEP_M,
) -> Simulation:
    """Ride `segments` at the crank power `power_w`, one value or one per segment.

    `headwind_mps` is the wind against the rider at their height, negative for a tailwind.
    The air density is computed from the elevation and `temperature_c` unless given.
    """
    n = len(segments)
    power = _per_segment(power_w, n, "power_w")
    if (power < 0).any():
        raise ValueError("power_w must be zero or more")
    headwind = _per_segment(headwind_mps, n, "headwind_mps")
    if not max_speed_mps > WALKING_SPEED_MPS:
        raise ValueError(f"max_speed_mps must be above {WALKING_SPEED_MPS}, got {max_speed_mps}")
    if not 0 <= initial_speed_mps <= max_speed_mps:
        raise ValueError(
            f"initial_speed_mps must be in [0, max_speed_mps], got {initial_speed_mps}"
        )
    if not step_m > 0:
        raise ValueError(f"step_m must be positive, got {step_m}")

    grades = segments.grade
    # Segment lengths are horizontal; the road itself is slightly longer on a slope.
    road_m = segments.length_m * np.sqrt(1.0 + grades**2)
    elevation = (segments.start_elevation_m + segments.end_elevation_m) / 2.0

    time_s = np.zeros(n)
    end_speed = np.zeros(n)
    walking = np.zeros(n, dtype=np.bool_)
    v = initial_speed_mps
    for i in range(n):
        density = (
            air_density_kg_m3(float(elevation[i]), temperature_c)
            if air_density is None
            else air_density
        )
        steps = max(1, math.ceil(float(road_m[i]) / step_m))
        dx = float(road_m[i]) / steps
        inertia = 0.5 * rider.mass_kg / dx
        wheel_power = float(power[i]) * rider.drivetrain_efficiency
        constant_force = slope_and_rolling_force_n(rider, float(grades[i]))
        drag_factor = 0.5 * density * rider.cda_m2
        wind = float(headwind[i])
        elapsed = 0.0
        for _ in range(steps):
            following = solve_speed_mps(
                wheel_power_w=wheel_power,
                constant_force_n=constant_force - inertia * v * v,
                drag_factor=drag_factor,
                headwind_mps=wind,
                inertia_kg_per_m=inertia,
                low=WALKING_SPEED_MPS,
                high=max_speed_mps,
            )
            if following <= WALKING_SPEED_MPS:
                walking[i] = True
            elapsed += 2.0 * dx / (v + following)
            v = following
        time_s[i] = elapsed
        end_speed[i] = v
    return Simulation(
        time_s=time_s, speed_mps=road_m / time_s, end_speed_mps=end_speed, walking=walking
    )


def _per_segment(values: float | FloatArray, n: int, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(n, float(array))
    if array.shape != (n,):
        raise ValueError(f"{name} has shape {array.shape}, expected one value or {n} values")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must only contain finite values")
    return array
