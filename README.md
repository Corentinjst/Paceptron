# Paceptron

[![CI](https://github.com/Corentinjst/Paceptron/actions/workflows/ci.yml/badge.svg)](https://github.com/Corentinjst/Paceptron/actions/workflows/ci.yml)

Paceptron (pace + perceptron) computes the most efficient effort distribution for a cyclist
over a GPX route and shows it on a map.

> Work in progress: the foundation (M0) and route ingestion (M1) are in place.

## What works so far: route ingestion

```python
from paceptron.ingestion.loader import load_track
from paceptron.ingestion.smoothing import smooth_elevation
from paceptron.ingestion.segmentation import segment_track

track = load_track("ride.gpx")           # GPX, TCX or FIT
profile = smooth_elevation(track)        # cleaned elevation profile
print(track.total_distance_m, profile.gain_m)
segments = segment_track(track)          # 100 m segments with grade and heading
```

- **Reading**: GPX (recorded tracks and planned routes), TCX and FIT become the same
  `Track`. Corrupted, truncated or incomplete files are rejected with a message saying what
  to fix.
- **Distance**: haversine formula on a spherical Earth.
- **Elevation**: GPS altitude is noisy, and summing every small rise overestimates the
  climbing. The profile is resampled every 5 m and smoothed with a Gaussian filter before
  computing the elevation gain.
- **Segments**: the route is cut into 100 m pieces, each with a grade (5% = 5 m of climbing
  per 100 m) and a heading (direction of travel, used later for the wind).

### Results

Measured against references ([details](docs/results/m1.md)):

| Check | Result |
| --- | --- |
| Distance vs the device, 3,607 real rides (Fister collection) | median absolute error 0.25%; 93% of rides within 1% above 18 km/h |
| Distance vs the device, 5 public FIT rides | all within 1% |
| Elevation gain vs the device ascent, 5 public FIT rides | median absolute error 5% |

Limits: at low speed (technical mountain-bike trails), GPS jitter inflates the distance by
about 1 to 3%. Device ascents are themselves manufacturer estimates, so they are a reference,
not ground truth.

## Requirements

- [uv](https://docs.astral.sh/uv/) (installs Python 3.12 automatically)
- Docker (optional, for the reproducible test image)

## Development

```bash
uv sync                                   # install dependencies
uv run ruff check .                       # lint
uv run ruff format .                      # format
uv run mypy core tests scripts data       # type-check (strict)
uv run pytest --cov=paceptron             # run tests with coverage
```

### Docker test image

```bash
docker build -t paceptron-test .
docker run --rm paceptron-test
```

### Fister dataset report

```bash
uv run python data/download_fister.py     # about 920 MB, kept in data/raw/ (not versioned)
uv run python scripts/fister_report.py    # writes docs/results/m1.md
```

The Fister collection is for research purposes only: no file or route from it is committed
or published, only aggregated results. Source: I. Fister Jr., S. Rauter, D. Fister,
I. Fister, *A collection of sport activity datasets with an emphasis on powermeter data*,
technical report, University of Maribor, 2017.

## Repository layout

```
core/       pacing engine (Python package `paceptron`)
data/       dataset download scripts (raw data in data/raw/, not versioned)
scripts/    evaluation scripts
docs/       results
tests/      test suite and small fixtures
```

## License

No license is granted: all rights reserved. The code is public for portfolio purposes only.
Test fixtures under `tests/fixtures/fitparse/` come from python-fitparse (MIT License).
