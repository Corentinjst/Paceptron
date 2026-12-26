"""Steps between consecutive points of a recorded ride, and which of them can be trusted."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from paceptron.ingestion.geo import FloatArray
from paceptron.ingestion.reference import MAX_GAP_S
from paceptron.ingestion.track import Track

MIN_SPEED_MPS = 1.0
"""Below this speed the rider is considered stopped."""


@dataclass(frozen=True, eq=False)
class RecordedSteps:
    """One array entry per step, so one less than the points of the track."""

    distance_m: FloatArray
    duration_s: FloatArray
    """NaN when a timestamp is missing."""
    speed_mps: FloatArray
    """GPS speed, 0 when the duration is unknown."""
    power_w: FloatArray
    """Power recorded at the end of the step, NaN when missing."""
    moving: npt.NDArray[np.bool_]
    """Recorded continuously while the rider was moving."""

    @property
    def usable(self) -> npt.NDArray[np.bool_]:
        """Moving, with a measured power."""
        usable: npt.NDArray[np.bool_] = self.moving & np.isfinite(self.power_w)
        return usable


def recorded_steps(track: Track) -> RecordedSteps:
    if track.time is None:
        raise ValueError("the track needs timestamps")
    if track.power_w is None:
        raise ValueError("the track needs a measured power")
    distance = np.diff(track.distance_m)
    # Missing timestamps give NaN durations, which fail every comparison.
    duration = np.diff(track.time) / np.timedelta64(1, "s")
    timed = duration > 0
    speed = np.divide(distance, duration, out=np.zeros(len(distance)), where=timed)
    return RecordedSteps(
        distance_m=distance,
        duration_s=duration,
        speed_mps=speed,
        power_w=track.power_w[1:],
        moving=timed & (duration <= MAX_GAP_S) & (speed >= MIN_SPEED_MPS),
    )
