"""TCX (Garmin Training Center XML) reader.

TCX stores activities as laps of track points. Besides position and altitude, each point
may carry the cumulative distance measured by the device (`DistanceMeters`), the heart rate,
and the power in the Garmin `ActivityExtension` (`TPX/Watts`). Courses (planned routes) use
the same track point structure and are read too.

The XML is parsed with defusedxml, which refuses entity tricks that could make a malicious
file exhaust memory or read local files.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from paceptron.ingestion.errors import UnreadableFileError
from paceptron.ingestion.track import Track, TrackPoint

_TCX = "{http://www.garmin.com/xmlschemas/TrainingCenterDatabase/v2}"
_EXT = "{http://www.garmin.com/xmlschemas/ActivityExtension/v2}"


@dataclass(frozen=True, slots=True)
class TcxActivity:
    """Raw content of a TCX file: the sport of its first activity and every track point."""

    sport: str | None
    points: list[TrackPoint]


def read_tcx(path: Path) -> Track:
    return Track.from_points(parse_tcx(path.read_bytes(), path.name).points, source=path.name)


def parse_tcx(data: bytes, name: str) -> TcxActivity:
    """Parse TCX content without cleaning the points. `name` is used in error messages."""
    try:
        root = fromstring(data)
    except (ParseError, DefusedXmlException) as error:
        raise UnreadableFileError(
            f"{name} is not a valid TCX file ({error}). "
            "Check that the file is complete and was exported as TCX."
        ) from error
    if root.tag != f"{_TCX}TrainingCenterDatabase":
        raise UnreadableFileError(
            f"{name} is XML but not a TCX file (root element is {root.tag!r}). "
            "Export the activity as TCX, or use GPX or FIT."
        )
    activity = root.find(f"{_TCX}Activities/{_TCX}Activity")
    return TcxActivity(
        sport=None if activity is None else activity.get("Sport"),
        points=[_to_track_point(element) for element in root.iter(f"{_TCX}Trackpoint")],
    )


def _to_track_point(element: Element) -> TrackPoint:
    return TrackPoint(
        latitude_deg=_float(element, f"{_TCX}Position/{_TCX}LatitudeDegrees"),
        longitude_deg=_float(element, f"{_TCX}Position/{_TCX}LongitudeDegrees"),
        elevation_m=_float(element, f"{_TCX}AltitudeMeters"),
        time=_time(element),
        power_w=_float(element, f"{_TCX}Extensions/{_EXT}TPX/{_EXT}Watts"),
        heart_rate_bpm=_float(element, f"{_TCX}HeartRateBpm/{_TCX}Value"),
        device_distance_m=_float(element, f"{_TCX}DistanceMeters"),
    )


def _float(element: Element, path: str) -> float | None:
    text = element.findtext(path)
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _time(element: Element) -> datetime | None:
    text = element.findtext(f"{_TCX}Time")
    if text is None:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None
