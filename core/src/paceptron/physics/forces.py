"""Forces on a cyclist and the link between power and speed.

Simplified form of the model of Martin et al. (1998). The power at the cranks, reduced by
the drivetrain losses, balances at the speed v:

- aerodynamic drag, 0.5 * rho * CdA * v_air * |v_air|. CdA (in m2) is the frontal area
  multiplied by the drag coefficient: the smaller and more streamlined the position, the
  lower it is. v_air is the speed relative to the air, the headwind added to v;
- rolling resistance of the tyres, m * g * Crr * cos(theta);
- the slope, m * g * sin(theta), which dominates in climbs and pulls in descents;
- inertia, m * a, when accelerating. The spin of the wheels is ignored (about 1% of m).
"""

import math
from dataclasses import dataclass

GRAVITY_MPS2 = 9.80665
STANDARD_AIR_DENSITY = 1.225
"""Air density at sea level and 15 C, in kg/m3."""

DEFAULT_CRR = 0.005
DEFAULT_DRIVETRAIN_EFFICIENCY = 0.976
"""Assumed values, used when nothing better is known."""

_MAX_STEADY_SPEED_MPS = 200.0


@dataclass(frozen=True, slots=True)
class Rider:
    """A rider and their bike. The default Crr and efficiency are assumptions, not measures."""

    mass_kg: float
    """Total mass: rider, bike and equipment."""
    cda_m2: float
    crr: float = DEFAULT_CRR
    drivetrain_efficiency: float = DEFAULT_DRIVETRAIN_EFFICIENCY

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mass_kg) and self.mass_kg > 0):
            raise ValueError(f"mass_kg must be positive, got {self.mass_kg}")
        for name in ("cda_m2", "crr"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be zero or more, got {value}")
        if not 0 < self.drivetrain_efficiency <= 1:
            raise ValueError(
                f"drivetrain_efficiency must be in (0, 1], got {self.drivetrain_efficiency}"
            )


def crank_power_w(
    rider: Rider,
    speed_mps: float,
    *,
    grade: float = 0.0,
    headwind_mps: float = 0.0,
    acceleration_mps2: float = 0.0,
    air_density: float = STANDARD_AIR_DENSITY,
) -> float:
    """Power needed at the cranks. Negative when the rider would have to brake.

    `headwind_mps` is negative for a tailwind.
    """
    drag_factor = 0.5 * air_density * rider.cda_m2
    v_air = speed_mps + headwind_mps
    force = (
        drag_factor * v_air * abs(v_air)
        + slope_and_rolling_force_n(rider, grade)
        + rider.mass_kg * acceleration_mps2
    )
    return speed_mps * force / rider.drivetrain_efficiency


def steady_speed_mps(
    rider: Rider,
    power_w: float,
    *,
    grade: float = 0.0,
    headwind_mps: float = 0.0,
    air_density: float = STANDARD_AIR_DENSITY,
) -> float:
    """Constant speed held at `power_w`; 0 when the rider would not move forward."""
    return solve_speed_mps(
        wheel_power_w=power_w * rider.drivetrain_efficiency,
        constant_force_n=slope_and_rolling_force_n(rider, grade),
        drag_factor=0.5 * air_density * rider.cda_m2,
        headwind_mps=headwind_mps,
        inertia_kg_per_m=0.0,
        low=0.0,
        high=_MAX_STEADY_SPEED_MPS,
    )


def slope_and_rolling_force_n(rider: Rider, grade: float) -> float:
    """Resisting force that does not depend on speed (negative when a descent pulls)."""
    theta = math.atan(grade)
    return rider.mass_kg * GRAVITY_MPS2 * (rider.crr * math.cos(theta) + math.sin(theta))


def solve_speed_mps(
    *,
    wheel_power_w: float,
    constant_force_n: float,
    drag_factor: float,
    headwind_mps: float,
    inertia_kg_per_m: float,
    low: float,
    high: float,
) -> float:
    """Speed v in [low, high] at which the wheel power balances the resisting forces:

        v * (inertia * v^2 + drag * v_air * |v_air| + constant force) = wheel power

    The total resisting force grows with v, so there is at most one crossing from a power
    surplus to a deficit. It is found with Newton steps, replaced by a bisection whenever
    they leave the bracket. Returns the nearest bound when there is no crossing inside.
    """

    def deficit(v: float) -> tuple[float, float]:
        """Missing power at speed v, and its derivative."""
        v_air = v + headwind_mps
        force = inertia_kg_per_m * v * v + drag_factor * v_air * abs(v_air) + constant_force_n
        slope = 2.0 * (inertia_kg_per_m * v + drag_factor * abs(v_air))
        return v * force - wheel_power_w, force + v * slope

    if deficit(high)[0] <= 0:
        return high
    if low > 0 and deficit(low)[0] >= 0:
        return low
    v = 0.5 * (low + high)
    for _ in range(100):
        missing, derivative = deficit(v)
        if missing > 0:
            high = v
        else:
            low = v
        following = v - missing / derivative if derivative > 0 else low
        if not low < following < high:
            following = 0.5 * (low + high)
        if abs(following - v) < 1e-9:
            return following
        v = following
    return v
