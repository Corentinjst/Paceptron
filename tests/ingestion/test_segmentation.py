from collections.abc import Callable

import numpy as np
import pytest

from paceptron.ingestion.geo import FloatArray
from paceptron.ingestion.segmentation import segment_track
from paceptron.ingestion.smoothing import smooth_elevation
from paceptron.ingestion.track import Track

TrackFactory = Callable[[FloatArray, FloatArray], Track]


def test_segments_cover_the_route_with_fixed_length(northbound_track: TrackFactory) -> None:
    distance = np.linspace(0.0, 1000.0, 201)
    segments = segment_track(northbound_track(distance, np.zeros_like(distance)))
    assert len(segments) == 10
    np.testing.assert_allclose(segments.length_m, 100.0, atol=1e-6)
    assert segments.start_m[0] == 0.0
    assert segments.end_m[-1] == pytest.approx(1000.0)


def test_last_segment_is_shorter(northbound_track: TrackFactory) -> None:
    distance = np.linspace(0.0, 1050.0, 211)
    segments = segment_track(northbound_track(distance, np.zeros_like(distance)))
    assert len(segments) == 11
    assert segments.length_m[-1] == pytest.approx(50.0)


def test_route_shorter_than_one_segment_gives_one_segment(northbound_track: TrackFactory) -> None:
    distance = np.array([0.0, 40.0])
    segments = segment_track(northbound_track(distance, np.zeros_like(distance)))
    assert len(segments) == 1
    assert segments.length_m[0] == pytest.approx(40.0)


def test_constant_grade_and_northward_heading(northbound_track: TrackFactory) -> None:
    distance = np.linspace(0.0, 3000.0, 601)
    track = northbound_track(distance, 200.0 + 0.08 * distance)  # 8% climb
    segments = segment_track(track)
    # The Gaussian filter flattens the very ends of the route; check the middle segments.
    np.testing.assert_allclose(segments.grade[5:-5], 0.08, atol=1e-4)
    np.testing.assert_allclose(segments.heading_deg, 0.0, atol=1e-6)


def test_raw_profile_can_be_used_instead_of_the_smoothed_one(
    northbound_track: TrackFactory,
) -> None:
    distance = np.array([0.0, 100.0, 200.0])
    track = northbound_track(distance, np.array([0.0, 10.0, 0.0]))
    raw = smooth_elevation(track, sigma_m=0.0)
    segments = segment_track(track, profile=raw)
    np.testing.assert_allclose(segments.grade, [0.1, -0.1], atol=1e-6)


def test_segment_length_is_configurable(northbound_track: TrackFactory) -> None:
    distance = np.linspace(0.0, 1000.0, 201)
    segments = segment_track(northbound_track(distance, np.zeros_like(distance)), length_m=250.0)
    assert len(segments) == 4


def test_non_positive_length_is_refused(northbound_track: TrackFactory) -> None:
    distance = np.array([0.0, 100.0])
    with pytest.raises(ValueError, match="length_m must be positive"):
        segment_track(northbound_track(distance, np.zeros_like(distance)), length_m=0.0)


def test_to_dataframe_has_one_row_per_segment(northbound_track: TrackFactory) -> None:
    distance = np.linspace(0.0, 500.0, 101)
    frame = segment_track(northbound_track(distance, np.zeros_like(distance))).to_dataframe()
    assert len(frame) == 5
    assert {"grade", "heading_deg", "length_m"} <= set(frame.columns)
