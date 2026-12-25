"""Compare a track with the distance measured by its recording device.

Devices stop counting distance while the recording is paused, but the GPS position can
still move between the last point before the pause and the first one after it (the rider
walked, or the device drifted). Comparing whole-ride totals would then blame our distance
for a difference that only comes from pauses. We therefore compare only the steps recorded
continuously, at most `max_gap_s` seconds apart.
"""

import numpy as np

from paceptron.ingestion.track import Track

MAX_GAP_S = 10.0


def distance_error_vs_device(track: Track, max_gap_s: float = MAX_GAP_S) -> float:
    """Relative error of the GPS distance against the device distance (0.01 means +1%).

    Only steps recorded at most `max_gap_s` seconds apart, with a device distance at both
    ends, are compared.
    """
    if track.time is None or track.device_distance_m is None:
        raise ValueError("the track needs timestamps and a device distance to be compared")
    gps_steps = np.diff(track.distance_m)
    device_steps = np.diff(track.device_distance_m)
    gaps_s = np.diff(track.time).astype("timedelta64[ms]").astype(np.float64) / 1000.0
    continuous = (gaps_s <= max_gap_s) & np.isfinite(device_steps) & np.isfinite(gaps_s)
    device_total = float(device_steps[continuous].sum())
    if device_total <= 0:
        raise ValueError("the device recorded no distance on continuously recorded steps")
    return float(gps_steps[continuous].sum()) / device_total - 1.0
