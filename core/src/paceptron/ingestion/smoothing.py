"""Elevation smoothing and elevation gain.

Recorded elevation is noisy: GPS altitude wanders by several metres, and even barometric
altitude has small steps. Summing every small rise of a raw profile overestimates the
elevation gain, often by 20 to 50%, and makes local grades meaningless.

The profile is first resampled on a regular distance grid (every `step_m` metres), so the
smoothing does not depend on how often the device recorded a point or on the speed. It is
then smoothed with a Gaussian filter: each elevation becomes a weighted average of its
neighbours, the weight decreasing with distance with a standard deviation of `sigma_m`.
The elevation gain is the sum of the rises of the smoothed profile.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from paceptron.ingestion.geo import FloatArray
from paceptron.ingestion.track import Track

RESAMPLE_STEP_M = 5.0
"""Spacing of the regular distance grid, in metres."""

SMOOTHING_SIGMA_M = 50.0
"""Standard deviation of the Gaussian filter, in metres of distance."""


@dataclass(frozen=True, eq=False)
class ElevationProfile:
    """Elevation on a regular distance grid: `elevation_m[i]` is at `distance_m[i]`."""

    distance_m: FloatArray
    elevation_m: FloatArray

    @property
    def gain_m(self) -> float:
        return elevation_gain_m(self.elevation_m)

    def elevation_at(self, distance_m: FloatArray) -> FloatArray:
        """Elevation at arbitrary distances along the route, by linear interpolation."""
        elevation: FloatArray = np.interp(distance_m, self.distance_m, self.elevation_m)
        return elevation


def resample_by_distance(
    distance_m: FloatArray, values: FloatArray, step_m: float = RESAMPLE_STEP_M
) -> tuple[FloatArray, FloatArray]:
    """Linearly interpolate `values` on a regular grid from 0 to the total distance.

    The grid spacing is as close as possible to `step_m` while ending exactly at the last
    point.
    """
    total = float(distance_m[-1])
    n_steps = max(1, round(total / step_m))
    grid = np.linspace(0.0, total, n_steps + 1)
    resampled: FloatArray = np.interp(grid, distance_m, values)
    return grid, resampled


def smooth_elevation(
    track: Track, step_m: float = RESAMPLE_STEP_M, sigma_m: float = SMOOTHING_SIGMA_M
) -> ElevationProfile:
    """Smoothed elevation profile of a track. `sigma_m = 0` only resamples."""
    grid, elevation = resample_by_distance(track.distance_m, track.elevation_m, step_m)
    if sigma_m > 0 and len(grid) > 1:
        actual_step = float(grid[1] - grid[0])
        # "nearest" repeats the first and last elevations beyond the ends of the route.
        elevation = gaussian_filter1d(elevation, sigma=sigma_m / actual_step, mode="nearest")
    return ElevationProfile(distance_m=grid, elevation_m=elevation)


def elevation_gain_m(elevation_m: FloatArray) -> float:
    """Sum of all rises between consecutive points, in metres."""
    return float(np.clip(np.diff(elevation_m), 0.0, None).sum())
