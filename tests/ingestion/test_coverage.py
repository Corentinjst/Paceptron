import pytest

from paceptron.ingestion.coverage import channel_coverage
from paceptron.ingestion.track import TrackPoint


def test_shares_count_points_carrying_each_channel() -> None:
    points = [
        TrackPoint(45.0, 6.0, elevation_m=100.0, power_w=200.0),
        TrackPoint(45.0, 6.0, elevation_m=100.0),
        TrackPoint(None, None, elevation_m=100.0, power_w=0.0),  # 0 W is a measured value
        TrackPoint(45.0, None),
    ]
    coverage = channel_coverage(points)
    assert coverage.n_points == 4
    assert coverage.position == 0.5
    assert coverage.elevation == 0.75
    assert coverage.power == 0.5
    assert coverage.time == 0.0


def test_no_points_gives_zero_coverage() -> None:
    coverage = channel_coverage([])
    assert coverage.n_points == 0
    assert coverage.position == 0.0


@pytest.mark.parametrize(("threshold", "expected"), [(0.75, True), (0.9, False)])
def test_has_all_uses_the_threshold(threshold: float, expected: bool) -> None:
    points = [TrackPoint(45.0, 6.0, elevation_m=100.0)] * 3 + [TrackPoint(45.0, 6.0)]
    coverage = channel_coverage(points)
    assert coverage.has_all("position", "elevation", threshold=threshold) is expected
