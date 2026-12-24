from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from paceptron.ingestion.errors import EmptyTrackError, MissingElevationError
from paceptron.ingestion.track import Track, TrackPoint


def point(lat: float | None, elevation: float | None = 100.0, **fields: object) -> TrackPoint:
    return TrackPoint(latitude_deg=lat, longitude_deg=6.0, elevation_m=elevation, **fields)  # type: ignore[arg-type]


def test_points_become_aligned_arrays() -> None:
    track = Track.from_points([point(45.0, 100.0), point(45.001, 101.0)], source="ride.gpx")
    assert track.n_points == 2
    np.testing.assert_array_equal(track.latitude_deg, [45.0, 45.001])
    np.testing.assert_array_equal(track.elevation_m, [100.0, 101.0])
    assert track.total_distance_m == pytest.approx(111.2, abs=0.1)


def test_points_without_position_are_dropped() -> None:
    points = [point(45.0), point(None), point(45.001), point(91.0), point(float("nan"))]
    track = Track.from_points(points, source="ride.gpx")
    np.testing.assert_array_equal(track.latitude_deg, [45.0, 45.001])


def test_no_points_is_rejected() -> None:
    with pytest.raises(EmptyTrackError, match=r"ride\.gpx contains no track points"):
        Track.from_points([], source="ride.gpx")


def test_a_single_located_point_is_rejected() -> None:
    with pytest.raises(EmptyTrackError, match=r"1 point\(s\) with a GPS position"):
        Track.from_points([point(45.0), point(None)], source="ride.gpx")


def test_missing_elevation_is_rejected() -> None:
    points = [point(45.0, None), point(45.001, None), point(45.002, 100.0)]
    with pytest.raises(MissingElevationError, match=r"ride\.gpx has no elevation data"):
        Track.from_points(points, source="ride.gpx")


def test_a_missing_elevation_is_interpolated_along_the_distance() -> None:
    # Points are equally spaced, so the gap is filled with the mean of its neighbours.
    points = [point(45.0, 100.0), point(45.001, None), point(45.002, 110.0)]
    track = Track.from_points(points, source="ride.gpx")
    assert track.elevation_m[1] == pytest.approx(105.0, abs=1e-6)


def test_optional_channels_are_none_when_absent_and_nan_when_partial() -> None:
    points = [point(45.0, power_w=200.0), point(45.001)]
    track = Track.from_points(points, source="ride.gpx")
    assert track.heart_rate_bpm is None
    assert track.time is None
    assert track.power_w is not None
    assert track.power_w[0] == 200.0
    assert np.isnan(track.power_w[1])


def test_times_are_stored_in_utc() -> None:
    paris = timezone(timedelta(hours=2))
    points = [
        point(45.0, time=datetime(2026, 6, 1, 10, 0, tzinfo=paris)),
        point(45.001, time=datetime(2026, 6, 1, 8, 0, 10, tzinfo=UTC)),
    ]
    track = Track.from_points(points, source="ride.gpx")
    assert track.time is not None
    assert str(track.time[0]) == "2026-06-01T08:00:00.000"
    assert str(track.time[1]) == "2026-06-01T08:00:10.000"


def test_arrays_of_different_lengths_are_refused() -> None:
    with pytest.raises(ValueError, match="elevation_m has 1 values, expected 2"):
        Track(
            latitude_deg=np.array([45.0, 45.1]),
            longitude_deg=np.array([6.0, 6.0]),
            elevation_m=np.array([100.0]),
        )


def test_to_dataframe_has_one_row_per_point_and_only_present_channels() -> None:
    points = [point(45.0, power_w=200.0), point(45.001, power_w=210.0)]
    frame = Track.from_points(points, source="ride.gpx").to_dataframe()
    assert list(frame.columns) == [
        "latitude_deg",
        "longitude_deg",
        "elevation_m",
        "distance_m",
        "power_w",
    ]
    assert len(frame) == 2


def test_a_track_that_does_not_move_is_rejected() -> None:
    with pytest.raises(EmptyTrackError, match=r"ride\.gpx does not move"):
        Track.from_points([point(45.0), point(45.0)], source="ride.gpx")
