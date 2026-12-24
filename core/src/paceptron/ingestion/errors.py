"""Errors raised while reading an activity or route file.

Every message is meant to be shown to the user as is: it says what is wrong with the
file and what to do about it. Messages only mention the file name, never its full path.
"""


class IngestionError(Exception):
    """Base class for every problem found while reading a track file."""


class UnsupportedFormatError(IngestionError):
    """The file extension is not one of the supported formats."""


class UnreadableFileError(IngestionError):
    """The file is corrupted, truncated or is not valid GPX, TCX or FIT."""


class EmptyTrackError(IngestionError):
    """The file has fewer than two points with a GPS position."""


class MissingElevationError(IngestionError):
    """The file has no usable elevation data."""
