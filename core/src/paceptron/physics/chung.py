"""Estimate the CdA of a rider from a recorded ride (Chung's virtual elevation method).

Knowing the power and the speed, the force balance of `forces.py` can be solved for the
slope: a rider who is slow despite a high power must be climbing. Adding up these slopes
gives a "virtual elevation" that depends on the assumed CdA. The right CdA is the one whose
virtual elevation matches the real one.

Over each recorded step, with d the distance and dt the duration:

    virtual rise = efficiency * P * dt / (m * g)     work of the rider
                   - Crr * d                         rolling resistance
                   - change of v^2 / (2 * g)         speed gained
                   - CdA * rho * v_air * |v_air| * d / (2 * m * g)

The rise is linear in the CdA, so a linear regression over the ride gives the best value.

Only the CdA is estimated. The mass and the Crr are assumptions, and an error on them is
absorbed by the CdA. Braking and drafting are invisible to the method: braking raises the
estimate and riding behind others lowers it.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from paceptron.ingestion.geo import FloatArray
from paceptron.ingestion.reference import MAX_GAP_S
from paceptron.ingestion.smoothing import ElevationProfile, smooth_elevation
from paceptron.ingestion.track import Track
from paceptron.physics.air import STANDARD_TEMPERATURE_C, air_density_kg_m3
from paceptron.physics.forces import (
    DEFAULT_CRR,
    DEFAULT_DRIVETRAIN_EFFICIENCY,
    GRAVITY_MPS2,
)

MIN_SPEED_MPS = 1.0
"""Below this speed the rider is considered stopped."""

MIN_DISTANCE_M = 5000.0
"""Shortest usable distance for an estimate."""

SPEED_SMOOTHING_STEPS = 3.0
"""Standard deviation of the Gaussian filter applied to the GPS speed, in recorded steps."""


@dataclass(frozen=True, slots=True)
class CdaEstimate:
    cda_m2: float
    rmse_m: float
    """Typical gap between the virtual and the real elevation, in metres."""
    distance_m: float
    """Distance used by the estimate, without stops, gaps and missing power."""


def estimate_cda(
    track: Track,
    *,
    mass_kg: float,
    crr: float = DEFAULT_CRR,
    drivetrain_efficiency: float = DEFAULT_DRIVETRAIN_EFFICIENCY,
    headwind_mps: float | FloatArray = 0.0,
    temperature_c: float = STANDARD_TEMPERATURE_C,
    profile: ElevationProfile | None = None,
) -> CdaEstimate:
    """Estimate the CdA from a ride with timestamps and a measured power.

    `mass_kg` is the total mass, bike included. `headwind_mps` is the wind against the rider
    at their height: one value, or one per step between two consecutive points.
    """
    if not (math.isfinite(mass_kg) and mass_kg > 0):
        raise ValueError(f"mass_kg must be positive, got {mass_kg}")
    if track.time is None:
        raise ValueError("the track needs timestamps to estimate a CdA")
    if track.power_w is None:
        raise ValueError("the track needs a measured power to estimate a CdA")
    n_steps = track.n_points - 1
    if np.ndim(headwind_mps) != 0 and np.shape(headwind_mps) != (n_steps,):
        raise ValueError(
            f"headwind_mps has shape {np.shape(headwind_mps)}, "
            f"expected one value or {n_steps} values"
        )
    if profile is None:
        profile = smooth_elevation(track)

    steps_m = np.diff(track.distance_m)
    # Missing timestamps give NaN durations, which fail the comparisons below.
    durations_s = np.diff(track.time) / np.timedelta64(1, "s")
    # A device records at each point the power of the step that has just ended.
    power = track.power_w[1:]
    elevation = profile.elevation_at(track.distance_m)
    rises_m = np.diff(elevation)

    timed = durations_s > 0
    raw_speed = np.divide(steps_m, durations_s, out=np.zeros(n_steps), where=timed)
    usable = timed & (durations_s <= MAX_GAP_S) & (raw_speed >= MIN_SPEED_MPS) & np.isfinite(power)
    distance_m = float(steps_m[usable].sum())
    if distance_m < MIN_DISTANCE_M:
        raise ValueError(
            f"only {distance_m / 1000:.1f} km are usable to estimate a CdA (moving, recorded "
            f"continuously, with power), at least {MIN_DISTANCE_M / 1000:.0f} km are needed"
        )

    speed = gaussian_filter1d(raw_speed, sigma=SPEED_SMOOTHING_STEPS, mode="nearest")
    point_speed = np.concatenate([speed[:1], (speed[:-1] + speed[1:]) / 2.0, speed[-1:]])
    density = air_density_kg_m3((elevation[:-1] + elevation[1:]) / 2.0, temperature_c)
    weight_n = mass_kg * GRAVITY_MPS2
    v_air = speed + headwind_mps

    rise_without_drag = (
        drivetrain_efficiency * power * durations_s / weight_n
        - crr * steps_m
        - np.diff(point_speed**2) / (2.0 * GRAVITY_MPS2)
    )
    drag_rise_per_cda = 0.5 * density * v_air * np.abs(v_air) * steps_m / weight_n

    # Steps that cannot be used follow the real elevation, so they do not weigh on the CdA.
    excess = np.cumsum(np.where(usable, rise_without_drag - rises_m, 0.0))
    drag = np.cumsum(np.where(usable, drag_rise_per_cda, 0.0))

    # excess = CdA * drag + a constant elevation offset.
    centred_drag = drag - drag.mean()
    centred_excess = excess - excess.mean()
    spread = float(centred_drag @ centred_drag)
    cda = float(centred_drag @ centred_excess) / spread if spread > 0 else math.nan
    if not cda > 0:
        raise ValueError(
            f"the estimated CdA ({cda:.3f} m2) is not physical: the recorded power does not "
            "match the speed and the elevation"
        )
    residuals = centred_excess - cda * centred_drag
    return CdaEstimate(
        cda_m2=cda, rmse_m=float(np.sqrt(np.mean(residuals**2))), distance_m=distance_m
    )
