"""FIT (Garmin Flexible and Interoperable Data Transfer) reader.

FIT is the binary format written by most bike computers. Each recorded point is a `record`
message. Positions are stored as "semicircles": a 32-bit integer where 2^31 semicircles
equal 180 degrees. The file ends with a CRC checksum, which lets us detect corrupted or
truncated files.
"""

from datetime import datetime
from pathlib import Path
from typing import Any

from garmin_fit_sdk import Decoder, Stream

from paceptron.ingestion.errors import UnreadableFileError
from paceptron.ingestion.track import Track, TrackPoint

SEMICIRCLES_TO_DEGREES = 180.0 / 2**31


def read_fit(path: Path) -> Track:
    data = path.read_bytes()
    checker = _decoder(data)
    if not checker.is_fit():
        raise UnreadableFileError(
            f"{path.name} is not a FIT file. Export the activity as FIT, or use GPX or TCX."
        )
    if not checker.check_integrity():
        raise UnreadableFileError(
            f"{path.name} is corrupted or incomplete (its checksum does not match). "
            "Copy the file from the device again."
        )
    # The checks above move the stream position, so decode with a fresh decoder.
    messages, errors = _decoder(data).read()
    if errors:
        raise UnreadableFileError(
            f"{path.name} could not be decoded ({errors[0]}). Copy the file from the device again."
        )

    records: list[dict[str, Any]] = list(messages.get("record_mesgs", []))  # type: ignore[arg-type]
    return Track.from_points([_to_track_point(r) for r in records], source=path.name)


def _decoder(data: bytes) -> Decoder:
    return Decoder(Stream.from_byte_array(bytearray(data)))


def _to_track_point(record: dict[str, Any]) -> TrackPoint:
    altitude = record.get("enhanced_altitude", record.get("altitude"))
    timestamp = record.get("timestamp")
    return TrackPoint(
        latitude_deg=_semicircles_to_degrees(record.get("position_lat")),
        longitude_deg=_semicircles_to_degrees(record.get("position_long")),
        elevation_m=_number(altitude),
        time=timestamp if isinstance(timestamp, datetime) else None,
        power_w=_number(record.get("power")),
        heart_rate_bpm=_number(record.get("heart_rate")),
        device_distance_m=_number(record.get("distance")),
    )


def _semicircles_to_degrees(value: object) -> float | None:
    number = _number(value)
    return None if number is None else number * SEMICIRCLES_TO_DEGREES


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)
