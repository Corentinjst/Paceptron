from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from paceptron.ingestion.errors import (
    EmptyTrackError,
    MissingElevationError,
    UnreadableFileError,
    UnsupportedFormatError,
)
from paceptron.ingestion.loader import load_track
from paceptron.ingestion.tcx import parse_tcx

FitWriter = Callable[[list[dict[str, Any]]], Path]

# --- GPX ---------------------------------------------------------------------------------


def test_gpx_track_segments_are_joined_in_order(fixtures_dir: Path) -> None:
    track = load_track(fixtures_dir / "two_segments.gpx")
    np.testing.assert_array_equal(track.latitude_deg, [45.0, 45.001, 45.002, 45.003])
    np.testing.assert_array_equal(track.elevation_m, [100.0, 101.0, 102.0, 103.0])
    # 0.003° of latitude is about 333.6 m.
    assert track.total_distance_m == pytest.approx(333.6, abs=0.1)


def test_gpx_extensions_give_power_and_heart_rate(fixtures_dir: Path) -> None:
    track = load_track(fixtures_dir / "two_segments.gpx")
    assert track.power_w is not None
    assert track.heart_rate_bpm is not None
    np.testing.assert_array_equal(track.power_w[:2], [200.0, 210.0])
    np.testing.assert_array_equal(track.heart_rate_bpm[:2], [140.0, 142.0])
    assert np.isnan(track.power_w[2])
    assert track.time is not None
    assert str(track.time[0]) == "2026-06-01T08:00:00.000"


def test_gpx_route_is_read_when_there_is_no_track(fixtures_dir: Path) -> None:
    track = load_track(fixtures_dir / "route.gpx")
    assert track.n_points == 3
    assert track.time is None
    np.testing.assert_array_equal(track.elevation_m, [200.0, 210.0, 220.0])


def test_gpx_without_points_is_rejected(fixtures_dir: Path) -> None:
    with pytest.raises(EmptyTrackError, match="no_points.gpx contains no track points"):
        load_track(fixtures_dir / "no_points.gpx")


def test_gpx_without_elevation_is_rejected(fixtures_dir: Path) -> None:
    with pytest.raises(MissingElevationError, match="no_elevation.gpx has no elevation data"):
        load_track(fixtures_dir / "no_elevation.gpx")


def test_truncated_gpx_is_rejected(fixtures_dir: Path) -> None:
    with pytest.raises(UnreadableFileError, match="truncated.gpx is not a valid GPX file"):
        load_track(fixtures_dir / "truncated.gpx")


# --- TCX ---------------------------------------------------------------------------------


def test_tcx_reads_all_laps_and_drops_points_without_position(fixtures_dir: Path) -> None:
    track = load_track(fixtures_dir / "ride.tcx")
    np.testing.assert_array_equal(track.latitude_deg, [45.0, 45.001, 45.003])
    assert track.device_distance_m is not None
    np.testing.assert_array_equal(track.device_distance_m, [0.0, 111.2, 333.6])


def test_tcx_reads_power_and_heart_rate(fixtures_dir: Path) -> None:
    track = load_track(fixtures_dir / "ride.tcx")
    assert track.power_w is not None
    assert track.heart_rate_bpm is not None
    np.testing.assert_array_equal(track.power_w[:2], [180.0, 190.0])
    np.testing.assert_array_equal(track.heart_rate_bpm[:2], [130.0, 135.0])
    assert np.isnan(track.power_w[2])


def test_tcx_missing_elevation_on_last_point_is_interpolated(fixtures_dir: Path) -> None:
    # The last point has no altitude: it is extrapolated flat from the last known value.
    track = load_track(fixtures_dir / "ride.tcx")
    assert track.elevation_m[2] == pytest.approx(101.0)


def test_tcx_computed_distance_matches_the_device_distance(fixtures_dir: Path) -> None:
    track = load_track(fixtures_dir / "ride.tcx")
    assert track.device_distance_m is not None
    assert track.total_distance_m == pytest.approx(track.device_distance_m[-1], rel=0.01)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("truncated.tcx", "truncated.tcx is not a valid TCX file"),
        ("not_tcx.tcx", "not_tcx.tcx is XML but not a TCX file"),
        ("entity_expansion.tcx", "entity_expansion.tcx is not a valid TCX file"),
    ],
)
def test_invalid_tcx_is_rejected(fixtures_dir: Path, name: str, message: str) -> None:
    with pytest.raises(UnreadableFileError, match=message):
        load_track(fixtures_dir / name)


# --- FIT ---------------------------------------------------------------------------------


def test_fit_records_are_read_with_all_channels(write_fit: FitWriter) -> None:
    path = write_fit(
        [
            {"lat": 45.0, "lon": 6.0, "altitude": 100.0, "power": 200, "heart_rate": 140},
            {"lat": 45.001, "lon": 6.0, "altitude": 101.0, "power": 210, "heart_rate": 141},
            {"altitude": 101.5},  # GPS lost: dropped
            {"lat": 45.002, "lon": 6.0, "altitude": 102.0, "distance": 222.4},
        ]
    )
    track = load_track(path)
    np.testing.assert_allclose(track.latitude_deg, [45.0, 45.001, 45.002], atol=1e-7)
    np.testing.assert_allclose(track.elevation_m, [100.0, 101.0, 102.0])
    assert track.power_w is not None
    np.testing.assert_array_equal(track.power_w[:2], [200.0, 210.0])
    assert track.device_distance_m is not None
    assert track.device_distance_m[2] == pytest.approx(222.4)
    assert track.time is not None
    assert str(track.time[0]) == "2026-06-01T08:00:00.000"


def test_fit_without_positions_is_rejected(write_fit: FitWriter) -> None:
    path = write_fit([{"altitude": 100.0, "power": 150}, {"altitude": 100.0, "power": 160}])
    with pytest.raises(EmptyTrackError, match="0 point"):
        load_track(path)


def test_corrupted_fit_is_rejected(write_fit: FitWriter) -> None:
    path = write_fit([{"lat": 45.0, "lon": 6.0, "altitude": 100.0}] * 3)
    data = bytearray(path.read_bytes())
    data[-5] ^= 0xFF  # flip one byte of the last record
    path.write_bytes(bytes(data))
    with pytest.raises(UnreadableFileError, match="activity.fit is corrupted or incomplete"):
        load_track(path)


def test_truncated_fit_is_rejected(write_fit: FitWriter) -> None:
    path = write_fit([{"lat": 45.0, "lon": 6.0, "altitude": 100.0}] * 3)
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(UnreadableFileError, match="activity.fit is corrupted or incomplete"):
        load_track(path)


def test_text_file_with_fit_extension_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "ride.fit"
    path.write_text("not a fit file")
    with pytest.raises(UnreadableFileError, match="ride.fit is not a FIT file"):
        load_track(path)


# --- Loader ------------------------------------------------------------------------------


def test_extension_is_case_insensitive(fixtures_dir: Path, tmp_path: Path) -> None:
    upper = tmp_path / "ROUTE.GPX"
    upper.write_bytes((fixtures_dir / "route.gpx").read_bytes())
    assert load_track(upper).n_points == 3


def test_unsupported_extension_lists_supported_formats(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedFormatError, match=r"ride\.kml .* Use one of: .gpx, .tcx, .fit"):
        load_track(tmp_path / "ride.kml")


def test_tcx_raw_parse_gives_sport_and_uncleaned_points(fixtures_dir: Path) -> None:
    activity = parse_tcx((fixtures_dir / "ride.tcx").read_bytes(), "ride.tcx")
    assert activity.sport == "Biking"
    assert len(activity.points) == 4  # includes the point without position
