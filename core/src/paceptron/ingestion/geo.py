"""Geodesy helpers on a spherical Earth.

Distances use the haversine formula on a sphere of mean Earth radius. Compared with the
exact ellipsoid, the error stays below about 0.3%, well within the 1% distance target.
All functions are vectorized: they accept arrays of coordinates in degrees.
"""

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

EARTH_RADIUS_M = 6_371_008.8
"""Mean Earth radius (IUGG), in metres."""


def haversine_m(
    lat1_deg: FloatArray, lon1_deg: FloatArray, lat2_deg: FloatArray, lon2_deg: FloatArray
) -> FloatArray:
    """Great-circle distance between pairs of points, in metres."""
    lat1, lon1, lat2, lon2 = (np.radians(a) for a in (lat1_deg, lon1_deg, lat2_deg, lon2_deg))
    half_chord = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    distance: FloatArray = 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(half_chord, 0, 1)))
    return distance


def step_distances_m(lat_deg: FloatArray, lon_deg: FloatArray) -> FloatArray:
    """Distance between each pair of consecutive points (length n - 1), in metres."""
    return haversine_m(lat_deg[:-1], lon_deg[:-1], lat_deg[1:], lon_deg[1:])


def cumulative_distance_m(lat_deg: FloatArray, lon_deg: FloatArray) -> FloatArray:
    """Distance from the first point to each point (length n, starts at 0), in metres."""
    return np.concatenate(([0.0], np.cumsum(step_distances_m(lat_deg, lon_deg))))


def initial_bearing_deg(
    lat1_deg: FloatArray, lon1_deg: FloatArray, lat2_deg: FloatArray, lon2_deg: FloatArray
) -> FloatArray:
    """Direction of travel from point 1 to point 2, in degrees clockwise from north.

    0° is north, 90° east, 180° south, 270° west. Used later to compare the riding
    direction with the wind direction.
    """
    lat1, lon1, lat2, lon2 = (np.radians(a) for a in (lat1_deg, lon1_deg, lat2_deg, lon2_deg))
    delta_lon = lon2 - lon1
    y = np.sin(delta_lon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(delta_lon)
    bearing: FloatArray = np.degrees(np.arctan2(y, x)) % 360.0
    return bearing
