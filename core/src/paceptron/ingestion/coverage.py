"""How complete the recorded channels of an activity are.

Used to select activities fit for calibration: the physics model of M2 needs, at the same
time, a GPS position (speed and heading), an elevation (grade) and a measured power.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from paceptron.ingestion.track import TrackPoint


@dataclass(frozen=True, slots=True)
class ChannelCoverage:
    """Share of points (0 to 1) carrying each channel, before any cleaning."""

    n_points: int
    position: float
    elevation: float
    power: float
    time: float
    device_distance: float

    def has_all(self, *channels: str, threshold: float = 0.9) -> bool:
        """True if every named channel is present on at least `threshold` of the points."""
        return all(getattr(self, channel) >= threshold for channel in channels)


def channel_coverage(points: Sequence[TrackPoint]) -> ChannelCoverage:
    n = len(points)

    def share(count: int) -> float:
        return count / n if n else 0.0

    return ChannelCoverage(
        n_points=n,
        position=share(
            sum(p.latitude_deg is not None and p.longitude_deg is not None for p in points)
        ),
        elevation=share(sum(p.elevation_m is not None for p in points)),
        power=share(sum(p.power_w is not None for p in points)),
        time=share(sum(p.time is not None for p in points)),
        device_distance=share(sum(p.device_distance_m is not None for p in points)),
    )
