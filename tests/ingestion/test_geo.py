import math

import numpy as np
import pytest

from paceptron.ingestion.geo import (
    EARTH_RADIUS_M,
    FloatArray,
    cumulative_distance_m,
    haversine_m,
    initial_bearing_deg,
)

# On a sphere, one degree of arc is 2 * pi * R / 360, about 111.195 km.
ONE_DEGREE_M = 2 * math.pi * EARTH_RADIUS_M / 360


def a(*values: float) -> FloatArray:
    return np.array(values, dtype=np.float64)


def test_one_degree_of_latitude_along_a_meridian() -> None:
    distance = haversine_m(a(45.0), a(6.0), a(46.0), a(6.0))
    assert distance[0] == pytest.approx(ONE_DEGREE_M, rel=1e-9)


def test_one_degree_of_longitude_on_the_equator() -> None:
    distance = haversine_m(a(0.0), a(10.0), a(0.0), a(11.0))
    assert distance[0] == pytest.approx(ONE_DEGREE_M, rel=1e-9)


def test_one_degree_of_longitude_shrinks_with_latitude() -> None:
    # At 60°N, a parallel has half the equator's circumference.
    distance = haversine_m(a(60.0), a(0.0), a(60.0), a(1.0))
    assert distance[0] == pytest.approx(ONE_DEGREE_M / 2, rel=1e-4)


def test_same_point_has_zero_distance() -> None:
    assert haversine_m(a(45.0), a(6.0), a(45.0), a(6.0))[0] == 0.0


def test_cumulative_distance_starts_at_zero_and_adds_steps() -> None:
    lat = a(45.0, 45.001, 45.003)
    lon = a(6.0, 6.0, 6.0)
    distance = cumulative_distance_m(lat, lon)
    assert distance[0] == 0.0
    assert distance[1] == pytest.approx(0.001 * ONE_DEGREE_M, rel=1e-6)
    assert distance[2] == pytest.approx(0.003 * ONE_DEGREE_M, rel=1e-6)


@pytest.mark.parametrize(
    ("lat2", "lon2", "expected"),
    [(46.0, 6.0, 0.0), (45.0, 7.0, 90.0), (44.0, 6.0, 180.0), (45.0, 5.0, 270.0)],
)
def test_bearing_points_to_the_cardinal_directions(
    lat2: float, lon2: float, expected: float
) -> None:
    bearing = initial_bearing_deg(a(45.0), a(6.0), a(lat2), a(lon2))[0]
    # Due east or west is only approximately 90° / 270° away from the equator.
    assert bearing == pytest.approx(expected, abs=0.5)
