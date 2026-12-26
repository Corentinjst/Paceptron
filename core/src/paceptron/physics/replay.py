"""Replay a recorded ride to compare the simulated time with the real one.

The measured power is averaged over each segment and given to the simulator, whose time is
compared with the real moving time. Segments that were not fully recorded (pause, GPS gap,
missing power) are still simulated, with the average power of the ride, so that the rider
arrives at the next segment at a plausible speed. They do not count in the comparison.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from paceptron.ingestion.geo import FloatArray
from paceptron.ingestion.segmentation import Segments
from paceptron.ingestion.track import Track
from paceptron.physics.simulation import Simulation
from paceptron.physics.steps import recorded_steps

MIN_COVERAGE = 0.95
"""Share of a segment that must be recorded for it to count in the comparison."""

NO_POWER_W = 1.0
DESCENT_GRADE = -0.01


@dataclass(frozen=True, eq=False)
class RecordedSegments:
    """What was measured on each segment of a ride."""

    power_w: FloatArray
    """Average measured power; the average of the ride where `complete` is False."""
    moving_time_s: FloatArray
    complete: npt.NDArray[np.bool_]


def record_segments(track: Track, segments: Segments) -> RecordedSegments:
    """Average the measurements of `track` over its `segments`."""
    steps = recorded_steps(track)
    usable = steps.usable
    if not usable.any():
        raise ValueError("no part of the ride was recorded with power while moving")
    boundaries = np.append(segments.start_m, segments.end_m[-1])

    def total(per_step: FloatArray) -> FloatArray:
        """Sum over each segment, sharing the steps that cross a boundary."""
        cumulative = np.concatenate([[0.0], np.cumsum(np.where(usable, per_step, 0.0))])
        shared: FloatArray = np.diff(np.interp(boundaries, track.distance_m, cumulative))
        return shared

    time_s = total(steps.duration_s)
    work_j = total(steps.power_w * steps.duration_s)
    complete = total(steps.distance_m) >= MIN_COVERAGE * segments.length_m
    average_power = float(work_j.sum() / time_s.sum())
    power = np.divide(work_j, time_s, out=np.zeros(len(segments)), where=time_s > 0)
    return RecordedSegments(
        power_w=np.where(complete, power, average_power), moving_time_s=time_s, complete=complete
    )


def longest_powerless_m(segments: Segments, recorded: RecordedSegments) -> float:
    """Longest distance in a row without any power, descents excepted.

    Coasting downhill is normal. Elsewhere, a long distance without power means that the
    sensor or the recording failed, and the ride says nothing about the physics.
    """
    powerless = ~recorded.complete | (recorded.power_w <= NO_POWER_W)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], powerless, [False]])))
    longest = 0.0
    for first, after in zip(edges[::2], edges[1::2], strict=True):
        length = float(segments.end_m[after - 1] - segments.start_m[first])
        rise = float(segments.end_elevation_m[after - 1] - segments.start_elevation_m[first])
        if rise / length > DESCENT_GRADE:
            longest = max(longest, length)
    return longest


def time_error(simulation: Simulation, recorded: RecordedSegments) -> float:
    """Relative error of the simulated time (0.01 means 1% too slow), on complete segments."""
    if not recorded.complete.any():
        raise ValueError("no segment of the ride is complete")
    simulated = float(simulation.time_s[recorded.complete].sum())
    return simulated / float(recorded.moving_time_s[recorded.complete].sum()) - 1.0
