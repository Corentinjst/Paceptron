"""TCX (Garmin Training Center XML) reader.

TCX stores activities as laps of track points. Besides position and altitude, each point
may carry the cumulative distance measured by the device (`DistanceMeters`), the heart rate,
and the power in the Garmin `ActivityExtension` (`TPX/Watts`). Courses (planned routes) use
the same track point structure and are read too.

The XML is parsed with defusedxml, which refuses entity tricks that could make a malicious
file exhaust memory or read local files.
"""

from datetime import datetime
from pathlib import Path
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import parse

from paceptron.ingestion.errors import UnreadableFileError
from paceptron.ingestion.track import Track, TrackPoint

_TCX = "{http://www.garmin.com/xmlschemas/TrainingCenterDatabase/v2}"
_EXT = "{http://www.garmin.com/xmlschemas/ActivityExtension/v2}"


def read_tcx(path: Path) -> Track:
    try:
        root = parse(path).getroot()
    except (ParseError, DefusedXmlException) as error:
        raise UnreadableFileError(
            f"{path.name} is not a valid TCX file ({error}). "
            "Check that the file is complete and was exported as TCX."
        ) from error
    if root is None or root.tag != f"{_TCX}TrainingCenterDatabase":
        found = "none" if root is None else repr(root.tag)
        raise UnreadableFileError(
            f"{path.name} is XML but not a TCX file (root element is {found}). "
            "Export the activity as TCX, or use GPX or FIT."
        )

    points = [_to_track_point(element) for element in root.iter(f"{_TCX}Trackpoint")]
    return Track.from_points(points, source=path.name)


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
