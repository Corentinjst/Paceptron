"""GPX reader.

A GPX file holds either recorded tracks (`<trk>`, possibly split into several segments, for
example after a pause) or planned routes (`<rte>`, as exported by route planners). Recorded
tracks are preferred; all their segments are joined in order. Heart rate and power are read
from the common Garmin `TrackPointExtension` and `<power>` extensions when present.
"""

from pathlib import Path
from xml.etree.ElementTree import Element

import gpxpy
import gpxpy.gpx

from paceptron.ingestion.errors import UnreadableFileError
from paceptron.ingestion.track import Track, TrackPoint


def read_gpx(path: Path) -> Track:
    try:
        with path.open(encoding="utf-8") as file:
            document = gpxpy.parse(file)
    except (gpxpy.gpx.GPXException, ValueError, UnicodeDecodeError) as error:
        raise UnreadableFileError(
            f"{path.name} is not a valid GPX file ({error}). "
            "Check that the file is complete and was exported as GPX."
        ) from error

    track_points: list[gpxpy.gpx.GPXTrackPoint | gpxpy.gpx.GPXRoutePoint] = [
        point for track in document.tracks for segment in track.segments for point in segment.points
    ]
    if not track_points:
        track_points = [point for route in document.routes for point in route.points]

    return Track.from_points([_to_track_point(p) for p in track_points], source=path.name)


def _to_track_point(point: gpxpy.gpx.GPXTrackPoint | gpxpy.gpx.GPXRoutePoint) -> TrackPoint:
    return TrackPoint(
        latitude_deg=point.latitude,
        longitude_deg=point.longitude,
        elevation_m=point.elevation,
        time=point.time,
        power_w=_extension_value(point.extensions, "power"),
        heart_rate_bpm=_extension_value(point.extensions, "hr"),
    )


def _extension_value(extensions: list[Element], local_name: str) -> float | None:
    """First numeric value of an extension element with this tag, ignoring namespaces."""
    for root in extensions:
        for element in root.iter():
            if element.tag.rsplit("}", 1)[-1] == local_name and element.text:
                try:
                    return float(element.text)
                except ValueError:
                    return None
    return None
