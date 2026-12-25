"""M1 validation criteria: distance within 1% and elevation gain within 10% of a reference.

Two kinds of references:
- geodesy: lengths on the WGS84 ellipsoid, computed independently of our haversine code;
- real activities (public FIT files, see tests/fixtures/fitparse/README.md): the distance
  and total ascent recorded by the device. Device totals are themselves estimates, so the
  gain criterion is checked on the median over all files.
"""

import statistics
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from paceptron.ingestion.fit import read_fit_session_totals
from paceptron.ingestion.geo import haversine_m
from paceptron.ingestion.loader import load_track
from paceptron.ingestion.reference import distance_error_vs_device
from paceptron.ingestion.smoothing import smooth_elevation

WGS84_A = 6_378_137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)

FIT_REFERENCES = [
    "2019-02-17-062644-ELEMNT-297E-195-0.fit",
    "Edge810-Vector-2013-08-16-15-35-10.fit",
    "coros-pace-2-cycling-misaligned-fields.fit",
    "garmin-edge-500-activity.fit",
    "sample-activity.fit",
]


def wgs84_meridian_arc_m(lat1_deg: float, lat2_deg: float) -> float:
    """Length of a meridian arc on the WGS84 ellipsoid, by numerical integration."""

    def radius_of_curvature(lat: float) -> float:
        return float(WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * np.sin(lat) ** 2) ** 1.5)

    length, _ = quad(radius_of_curvature, np.radians(lat1_deg), np.radians(lat2_deg))
    return float(length)


@pytest.mark.parametrize(("lat1", "lat2"), [(0.0, 1.0), (44.5, 45.5), (60.0, 61.0)])
def test_distance_along_a_meridian_is_within_1_percent_of_wgs84(lat1: float, lat2: float) -> None:
    ours = haversine_m(np.array([lat1]), np.array([6.0]), np.array([lat2]), np.array([6.0]))[0]
    assert ours == pytest.approx(wgs84_meridian_arc_m(lat1, lat2), rel=0.01)


def test_distance_along_the_equator_is_within_1_percent_of_wgs84() -> None:
    reference = WGS84_A * np.radians(1.0)
    ours = haversine_m(np.array([0.0]), np.array([10.0]), np.array([0.0]), np.array([11.0]))[0]
    assert ours == pytest.approx(reference, rel=0.01)


@pytest.mark.parametrize("name", FIT_REFERENCES)
def test_distance_is_within_1_percent_of_the_device(fixtures_dir: Path, name: str) -> None:
    track = load_track(fixtures_dir / "fitparse" / name)
    assert abs(distance_error_vs_device(track)) < 0.01


def test_median_gain_error_is_within_10_percent_of_the_devices(fixtures_dir: Path) -> None:
    errors = []
    for name in FIT_REFERENCES:
        path = fixtures_dir / "fitparse" / name
        device_ascent = read_fit_session_totals(path).ascent_m
        assert device_ascent
        gain = smooth_elevation(load_track(path)).gain_m
        errors.append(abs(gain / device_ascent - 1))
    assert statistics.median(errors) < 0.10
