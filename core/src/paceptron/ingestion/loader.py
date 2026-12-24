"""Entry point: read any supported activity or route file into a `Track`."""

from collections.abc import Callable
from pathlib import Path

from paceptron.ingestion.errors import UnsupportedFormatError
from paceptron.ingestion.fit import read_fit
from paceptron.ingestion.gpx import read_gpx
from paceptron.ingestion.tcx import read_tcx
from paceptron.ingestion.track import Track

READERS: dict[str, Callable[[Path], Track]] = {
    ".gpx": read_gpx,
    ".tcx": read_tcx,
    ".fit": read_fit,
}


def load_track(path: Path | str) -> Track:
    """Read a GPX, TCX or FIT file, chosen by its extension (case-insensitive).

    Raises a subclass of `IngestionError` with a user-facing message when the file cannot
    be used.
    """
    path = Path(path)
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        supported = ", ".join(READERS)
        raise UnsupportedFormatError(
            f"{path.name} has an unsupported format. Use one of: {supported}."
        )
    return reader(path)
