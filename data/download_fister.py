"""Download the Fister et al. cycling activity collection (Sport5.zip, about 920 MB).

The archive holds 6,082 anonymised TCX activities from 4 athletes, exported from Garmin
Connect. It is kept zipped in data/raw/ (never committed): the scripts read the files
directly inside the archive, which would take about 16 GB once extracted.

Terms of use: research purposes only. Cite the technical report below. Do not publish
routes or anything that could reveal the athletes' identity or locations.

    I. Fister Jr., S. Rauter, D. Fister, I. Fister. "A collection of sport activity
    datasets with an emphasis on powermeter data". Technical report, University of
    Maribor, 2017.

Usage: uv run python data/download_fister.py
"""

import sys
import urllib.request
from pathlib import Path

URL = "https://www.iztok-jr-fister.eu/static/publications/Sport5.zip"
EXPECTED_SIZE = 919_751_720
DESTINATION = Path(__file__).parent / "raw" / "Sport5.zip"
CHUNK_SIZE = 1 << 20


def main() -> int:
    if DESTINATION.exists() and DESTINATION.stat().st_size == EXPECTED_SIZE:
        print(f"Already downloaded: {DESTINATION}")
        return 0
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    partial = DESTINATION.with_suffix(".zip.part")
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL) as response, partial.open("wb") as output:
        received = 0
        while chunk := response.read(CHUNK_SIZE):
            output.write(chunk)
            received += len(chunk)
            print(f"\r{received / 1e6:7.0f} / {EXPECTED_SIZE / 1e6:.0f} MB", end="", flush=True)
    print()
    if received != EXPECTED_SIZE:
        print(f"Unexpected size: {received} bytes instead of {EXPECTED_SIZE}.", file=sys.stderr)
        return 1
    partial.rename(DESTINATION)
    print(f"Saved to {DESTINATION}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
