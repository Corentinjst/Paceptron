"""Cut a route into fixed-length segments.

Each segment is the unit the optimizer will pace later: one target power per segment. A
segment has a constant grade and heading:

- the grade is the elevation change of the smoothed profile divided by the horizontal
  length (0.05 means 5%: 5 m of climbing per 100 m);
- the heading is the direction from the segment start to its end, in degrees clockwise
  from north, used later to compute the wind component along the route.

Segments are `length_m` long, except the last one, which ends with the route and may be
shorter.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from paceptron.ingestion.geo import FloatArray, initial_bearing_deg
from paceptron.ingestion.smoothing import ElevationProfile, smooth_elevation
from paceptron.ingestion.track import Track

SEGMENT_LENGTH_M = 100.0


@dataclass(frozen=True, eq=False)
class Segments:
    """All segments of a route, one array entry per segment."""

    start_m: FloatArray
    end_m: FloatArray
    start_elevation_m: FloatArray
    end_elevation_m: FloatArray
    heading_deg: FloatArray

    def __len__(self) -> int:
        return len(self.start_m)

    @property
    def length_m(self) -> FloatArray:
        return self.end_m - self.start_m

    @property
    def grade(self) -> FloatArray:
        return (self.end_elevation_m - self.start_elevation_m) / self.length_m

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "start_m": self.start_m,
                "end_m": self.end_m,
                "length_m": self.length_m,
                "start_elevation_m": self.start_elevation_m,
                "end_elevation_m": self.end_elevation_m,
                "grade": self.grade,
                "heading_deg": self.heading_deg,
            }
        )


def segment_track(
    track: Track,
    length_m: float = SEGMENT_LENGTH_M,
    profile: ElevationProfile | None = None,
) -> Segments:
    """Cut `track` into segments, using `profile` (smoothed by default) for elevations."""
    if length_m <= 0:
        raise ValueError(f"length_m must be positive, got {length_m}")
    if profile is None:
        profile = smooth_elevation(track)

    total = track.total_distance_m
    boundaries = np.arange(0.0, total, length_m)
    # A last piece shorter than a millimetre is a rounding artefact, not a segment.
    if total - boundaries[-1] < 1e-3 and len(boundaries) > 1:
        boundaries = boundaries[:-1]
    boundaries = np.append(boundaries, total)

    elevation = profile.elevation_at(boundaries)
    latitude = np.interp(boundaries, track.distance_m, track.latitude_deg)
    longitude = np.interp(boundaries, track.distance_m, track.longitude_deg)
    return Segments(
        start_m=boundaries[:-1],
        end_m=boundaries[1:],
        start_elevation_m=elevation[:-1],
        end_elevation_m=elevation[1:],
        heading_deg=initial_bearing_deg(latitude[:-1], longitude[:-1], latitude[1:], longitude[1:]),
    )
