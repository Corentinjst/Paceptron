# Paceptron

[![CI](https://github.com/Corentinjst/Paceptron/actions/workflows/ci.yml/badge.svg)](https://github.com/Corentinjst/Paceptron/actions/workflows/ci.yml)

Paceptron (pace + perceptron) computes the most efficient effort distribution for a cyclist
over a GPX route and shows it on a map.

> Work in progress: the foundation (M0), route ingestion (M1) and the physics engine (M2) are
> in place. The accuracy target of M2 is met for one of the two riders tested, not for the
> other (see [the results](#accuracy-on-real-rides)).

## What works so far: route ingestion

```python
from paceptron.ingestion.loader import load_track
from paceptron.ingestion.smoothing import smooth_elevation
from paceptron.ingestion.segmentation import segment_track

track = load_track("ride.gpx")  # GPX, TCX or FIT
profile = smooth_elevation(track)  # cleaned elevation profile
print(track.total_distance_m, profile.gain_m)
segments = segment_track(track)  # 100 m segments with grade and heading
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

## Physics engine: from power to speed

```python
from paceptron.physics.forces import Rider
from paceptron.physics.simulation import simulate

rider = Rider(mass_kg=80, cda_m2=0.32)  # total mass, bike included
ride = simulate(segments, power_w=200, rider=rider)  # or one power per segment
print(ride.total_time_s, ride.speed_mps)
```

The power at the pedals, minus about 2.4% lost in the drivetrain, fights four things:

- **Air drag**, which grows with the square of the speed relative to the air. It depends on
  the **CdA** (in m²): the frontal area of the rider multiplied by how badly it slips through
  the air. A lower, more compact position means a smaller CdA.
- **Rolling resistance** of the tyres, set by the coefficient **Crr**.
- **The slope**, which dominates in climbs and pushes in descents.
- **Inertia**: speeding up costs energy, given back when slowing down. The simulated rider
  carries momentum from one segment to the next.

Assumptions: Crr 0.005 and drivetrain efficiency 0.976 by default, speed capped at 65 km/h
because riders brake in descents (bends are not modelled), walking pace (3.6 km/h) when the
power is too low for the slope, and no drafting behind other riders. The engine is tested on
cases computed by hand and [on real rides](#accuracy-on-real-rides).

### Finding the CdA

The CdA is rarely known. There are two ways to get a value, and both are **estimates**.

**From a ride with a power meter** (Chung's "virtual elevation" method). Power and speed tell
how steep the road must have been: slow despite a high power means climbing. Adding up these
slopes draws a virtual elevation profile, which depends on the CdA. The right CdA is the one
that makes it match the real profile.

```python
from paceptron.physics.chung import estimate_cda

estimate = estimate_cda(track, mass_kg=80)
print(estimate.cda_m2, estimate.rmse_m)  # rmse_m: gap between the two profiles
```

Stops, recording gaps and points without power are skipped. Mass and Crr are assumed, so an
error on them ends up in the CdA, and so do an unknown wind, braking or drafting.

**From the riding position**, without any sensor (`paceptron.physics.position`):

| Position | Typical CdA (m²) |
| --- | ---: |
| Hands on the tops | 0.36 |
| Hands in the drops | 0.31 |
| Time-trial bars | 0.25 |

Rounded from the wind-tunnel values of Jeukendrup and Martin (2001) for a single rider, as
tabulated by [Defraeye et al. (2010)](https://doi.org/10.1016/j.jbiomech.2010.01.025), who
measured 0.270, 0.243 and 0.211 on another rider: the spread between people is large.

### Wind

Riding into the wind costs far more than a tailwind gives back. `paceptron.physics.weather`
keeps the part of the wind that blows against the direction of travel:

```python
from paceptron.physics.weather import headwind_mps

# 6 m/s wind coming from the west (270°), measured 10 m above the ground
wind = headwind_mps(6.0, 270.0, segments.heading_deg)
ride = simulate(segments, power_w=200, rider=rider, headwind_mps=wind)
```

Weather services give the wind 10 m above the ground. It is weaker at rider height, so it is
multiplied by 0.5: an assumption, not a measurement. Other limits: crosswinds are ignored, and
the historical wind is an average over about 25 km, without gusts, local terrain or shelter.

### Accuracy on real rides

Each ride of the test set is replayed with its measured power, and the simulated time is
compared with the real moving time ([details](docs/results/m2.md)). The CdA comes from older
rides of the same athlete. Target: a median error below 5% for each athlete.

| Athlete (Fister collection) | Test rides | Median absolute error | Median error | Target |
| --- | ---: | ---: | ---: | --- |
| 2, long-distance triathlete | 154 | 5.8% | -4.8% (too fast) | **not met** |
| 3, road cyclist | 33 | 3.9% | +1.1% | met |

The apparent CdA of athlete 2 changes over the years, so a single value does not describe
them well. Mass, position and bike are unknown, and riding behind others cannot be detected.
Taking the historical wind into account barely changes the time error.

## Requirements

- [uv](https://docs.astral.sh/uv/) (installs Python 3.12 automatically)
- Docker (optional, for the reproducible test image)

## Development

```bash
uv sync                                   # install dependencies
uv run ruff format .                      # format
scripts/check.sh                          # every CI check: lint, format, types, data, tests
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

### Historical weather and physics report

```bash
uv run python data/download_weather.py    # about 7 minutes, kept in data/raw/weather/
uv run python scripts/physics_report.py   # calibration rides only, printed
```

Needed to validate the physics on the Fister rides. To protect the athletes, only whole years
on a 25 km grid are requested: no exact position, no ride date.

[Weather data by Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), based on ERA5 from the
Copernicus Climate Change Service. The values are converted to CSV, otherwise unchanged. The
free API is for non-commercial use.

## Repository layout

```
core/       pacing engine (Python package `paceptron`)
data/       dataset and weather download scripts (raw data in data/raw/, not versioned)
scripts/    evaluation scripts
docs/       results
tests/      test suite and small fixtures
```

## License

No license is granted: all rights reserved. The code is public for portfolio purposes only.
Test fixtures under `tests/fixtures/fitparse/` come from python-fitparse (MIT License).
