# Paceptron: specification

Dec 24, 2026 · @Corentin

## Vision and guidelines

Paceptron (pace + perceptron) is a web application that, given a GPX route and a rider profile, computes the most efficient effort distribution and shows it on a map. It is a portfolio project (software engineering and ML), built by a developer who is new to cycling and has no power meter.

**Scope**

- Core of the project: milestones M0 to M4.
- Bonus: M5 (deep learning). Polish: M6.
- Optional extension: compare the optimizer with a reinforcement learning agent (Gymnasium, Stable-Baselines3).

**Guidelines for Claude Code**

1. Work on one milestone at a time and only move on once its validation criteria are met.
2. Write tests alongside the code, starting with physical cases that can be computed by hand.
3. Explain cycling concepts (CdA, critical power, W′) in the README and in the code.
4. Never present an estimated value as a measured one.
5. Ask before adding a paid service or a dependency on an external platform.
6. Talk with the project owner in French.
7. Write the whole codebase in English: names, comments, tests, commit messages, README, this specification and the repository documentation.
8. Ship the application entirely in English: interface, error messages, PDF exports.

## User journey and UX

A visitor must get a first result in one click, with no account and no sensor.

### 1. Home

Animated 3D map of a mountain pass with two virtual riders. Two actions: “Try a sample rider” and “Create my profile”.

### 2. Rider profile

- Essentials: weight, height, level (beginner, amateur, expert), bike type and weight.
- Position: hands on the tops, in the drops, or time-trial (used to estimate CdA).
- Advanced and optional: critical power, W′, maximum heart rate, FIT file import.
- If power is unknown, it is estimated from the level and displayed as “estimated”.

### 3. Route and conditions

- Route library or GPX import.
- Display: distance, elevation gain, elevation profile, detected climbs (climb detection is planned for M3).
- Start date and time, with automatic weather when a forecast exists, otherwise manual wind and temperature settings.
- Goal: “As fast as possible” or “Finish comfortably”.

### 4. Computation

Progress shown with the real steps (elevation cleaning, segmentation, wind, optimization), then the result is displayed automatically.

### 5. Results

- Predicted time with an uncertainty margin, average speed, gain over a constant effort.
- Map colored by recommended power.
- Elevation, power and remaining W′ chart, synchronized with the map.
- Race against a constant-power “ghost”.
- Pacing sheet in watts and in perceived effort (“easy”, “steady”, “hard”).

### 6. Adjust and export

Change an assumption (wind, weight, conservative start), compare two scenarios side by side, export as PDF or route file, share a link.

### Error cases to handle

- Unreadable GPX: clear message saying what to fix.
- Missing elevation: filled in from a terrain model (from M3; until then, the file is rejected with a clear message).
- Route too hard for the profile: warning, no unrealistic strategy.
- Estimated data: wider uncertainty, and a note that the advice is neither medical nor validated on the road.

## Features and computation model

| Feature | Content | Milestone |
| --- | --- | --- |
| Ingestion | GPX, FIT and TCX, elevation smoothing, segments with grade and heading | M1 |
| Simulation | Power to speed, with wind and weather | M2 |
| Web application | Profile, route selection or import, map, charts | M3 |
| Strategy | Power optimization under a physiological constraint | M4 |
| Scenarios | Comparison, PDF and file export, share link | M4, M6 |
| Personalization | Predicted heart-rate drift and fatigue | M5 |
| Demo | 3D ghost race, fictional profiles, preloaded routes | M6 |

### Physics

Crank power (Martin et al. model, proposed simplified form). v is ground speed, v\_air the speed relative to the air, θ the slope angle, η the drivetrain efficiency:

```latex
P = \frac{v}{\eta}\left(\tfrac{1}{2}\rho\,C_dA\,v_{air}|v_{air}| + mg\,(C_{rr}\cos\theta + \sin\theta) + ma\right)
```

### Fatigue

W′ is the energy available above critical power (CP). Above CP, it is depleted at a rate of P − CP. Below CP, proposed differential recovery:

```latex
\frac{dW'_{bal}}{dt} = (CP - P)\,\frac{W'_0 - W'_{bal}}{W'_0}
```

### Optimization

Minimize total time, with remaining W′ always positive and bounded power. Planned tools: CasADi and IPOPT. The baseline is a constant power subject to the same constraints.

## Architecture and technologies

The computation engine is a Python library independent of the interface and of any external platform.

| Layer | Technologies |
| --- | --- |
| Engine | Python, NumPy, pandas, SciPy, gpxpy, garmin-fit-sdk, defusedxml, CasADi, IPOPT |
| API | FastAPI as a Python function on Vercel, no long-running worker |
| Interface | React, TypeScript, MapLibre GL, deck.gl, Apache ECharts |
| Machine learning | PyTorch, MLflow, ONNX |
| Quality and deployment | uv (workspace), pytest, pytest-cov, Ruff, mypy (strict), Playwright, Docker, GitHub Actions |

**Hosting: Vercel.** On the free plan (personal, non-commercial use), a function runs for at most 300 s, and a Python bundle is limited to 500 MB ([Vercel limits](https://vercel.com/docs/functions/limitations)). RQ, initially planned, is dropped because it needs a long-running process. From M3, check that CasADi and IPOPT deploy. For M5, run inference with ONNX Runtime without bundling PyTorch.

**Docker** is not used for hosting: it is a reproducible test image (installs the engine and runs the tests), built in CI.

**Layout**: uv workspace; each Python folder (`core/`, then `api/`, `ml/`) is a package with its own dependencies, so that the Vercel deployment bundles neither PyTorch nor the ML code. Folders are created at the milestone that needs them.

**License**: none. The code is public for portfolio purposes, all rights reserved.

Proposed tree:

```
core/        engine: ingestion, physics, fatigue, optimization
api/         FastAPI and computation tasks
web/         React application
ml/          data preparation, training, evaluation
data/        download scripts (no personal data versioned)
tests/       unit, integration, end-to-end
```

All sources feed a single internal “rider profile” format (weight, CP, W′, history):

1. Manual entry or fictional profile.
2. Import of FIT or GPX files provided by the rider.
3. Later, external connectors (Intervals.icu, Garmin), after checking their terms.

## Milestones and validation

The order is M0 to M6, with a first online version from M3. Numeric thresholds are proposals to be adjusted after the first measurements.

### M0. Foundation

Repository, tooling, continuous integration: uv workspace, Ruff, strict mypy, pytest with coverage measurement (no threshold), Docker test image, GitHub Actions. Work on branches with pull requests to `main`.

- [x] Lint and tests pass in CI
- [x] The Docker image builds

### M1. Ingestion

Read GPX, FIT and TCX (format of the Fister collections), smooth elevation, segment.

Choices made:
- All formats become one `Track` (NumPy arrays). Points without a GPS position are dropped; a few missing elevations are interpolated; files with no elevation are rejected.
- FIT is read with the official `garmin-fit-sdk` (typed), TCX with an own parser on `defusedxml`, GPX with `gpxpy`. The format is chosen by the file extension.
- Distance: haversine on a spherical Earth (error below 0.3% against the WGS84 ellipsoid).
- Elevation: resampled every 5 m of distance, then Gaussian smoothing (sigma 50 m); gain is the sum of the rises of the smoothed profile.
- Segments: fixed 100 m (configurable), with grade and heading; the last one may be shorter.
- Distance is compared with the device distance on continuously recorded steps only (at most 10 s apart): devices stop counting during pauses while the GPS position can still move.
- Device ascents are manufacturer estimates, so the gain criterion is checked on the median over reference rides.

Results ([details](docs/results/m1.md)):

- [x] Distance within 1% of a reference: within 1% of WGS84 arcs; on 5 public FIT rides, every ride within 1% of the device; on 3,607 Fister rides, median absolute error 0.25% (0.16% and 93% of rides within 1% above 18 km/h; slow mountain-bike rides are inflated by GPS jitter).
- [x] Elevation gain within 10% of a reference: synthetic profiles within 10%; median absolute error of 5% against the device ascent on 5 public FIT rides.
- [x] Corrupted or incomplete files rejected with a clear message

### M2. Physics engine

Power to speed, weather, CdA estimation (Chung method).

**Prerequisite, done during M1 (passed: athlete 2 has 594 qualifying rides, see [results](docs/results/m1.md)):** an audit script counts, per rider, the bike rides containing GPS, elevation and power together (on at least 90% of points). Proposed threshold to continue: at least 30 outdoor rides for a single rider, 20 for calibration and 10 for testing. Otherwise, stop and look for another source.

Choices made:
- Speed is simulated with inertia: the rider carries momentum from one segment to the next. It is capped at 65 km/h by default (assumed braking in descents); bends are not modelled.
- Only the CdA is estimated, with Chung's method on each calibration ride, then the median per athlete. The total mass (80 kg) and the Crr (0.005) are assumed.
- Riders without a power meter get a typical CdA by position, from published wind-tunnel values.
- Historical wind comes from Open-Meteo (ERA5), requested by whole years on a 25 km grid to protect the athletes. The wind at 10 m is multiplied by 0.5 at rider height (assumption).
- Validation on athletes 2 and 3 separately: oldest 70% of the rides for calibration, most recent 30% for testing. The protocol was committed before the test rides were evaluated, once.

Results ([details](docs/results/m2.md)):

- [x] Analytical tests: flat with no wind, steep climb, headwind versus tailwind
- [ ] Time error measured on rides not used for calibration (target: median below 5% for each athlete). **Measured, target not met**: 3.9% for athlete 3 (33 rides), but 5.8% for athlete 2 (154 rides), whose simulated times are 4.8% too short in the median.

What the calibration rides say about athlete 2 (the test rides were not used to look for causes):
- The apparent CdA is not constant: about 0.38 in the first sixth of the rides, 0.30 in the fifth, 0.32 in the last. Position, bike, clothing, drafting or the power meter may have changed; the files do not say.
- Calibrating on the 10 to 50 previous rides only does not help: 2.5% to 2.8%, against 2.7% with all the previous rides.
- Descents steeper than 4% are simulated 13% too fast, but they are only 4% of the time.
- The wind does not reduce the time error in a visible way.

### M3. First online version

GPX import, chosen power, simulation on the map.

- [ ] An example testable in one click on the public URL
- [ ] End-to-end test with Playwright

### M4. Fatigue and optimization

W′bal, optimization, scenario comparison.

- [ ] W′ never becomes negative
- [ ] The optimized time is never worse than constant power, under equal constraints
- [ ] On flat terrain with no wind, the strategy is nearly constant

### M5. Deep learning personalization

Predict heart rate and its drift (TCN, then Transformer).

- [ ] Simple baseline established before any neural network
- [ ] The model beats it on riders never seen
- [ ] Reproducible results tracked in MLflow

### M6. Portfolio polish

- [ ] 3D ghost race
- [ ] README with architecture diagram, results and limitations
- [ ] Demo video

## Data and validation protocol

Development does not depend on any personal data of the project owner.

| Source | Content | Use | To check |
| --- | --- | --- | --- |
| [Fister et al. collections](https://www.researchgate.net/publication/320851785_A_collection_of_sport_activity_datasets_with_an_emphasis_on_powermeter_data) | 6,082 anonymized TCX activities from 4 athletes (3,757 bike rides with GPS, 1,708 with GPS, elevation and power on at least 90% of points) | Parsing (M1), physics (M2) | Presence of GPS and power. Research only, tracks must not be published |
| [GoldenCheetah OpenData](https://osf.io/6hfpz/) | Power, HR, cadence, distance, elevation, no GPS | Fatigue and deep learning (M4, M5) | Filter cycling, remove outliers |
| [Geospatial race results](https://www.researchgate.net/publication/384929754_Geospatial_Road_Cycling_Race_Results_Data_Set) | GPX tracks and race results | Demo routes | License |
| [Open-Meteo](https://open-meteo.com/en/terms) | Historical weather and forecasts | Wind, temperature | Non-commercial use, attribution |
| IGN or Copernicus | Elevation | Correct the profile | Access and license |
| Synthetic data | Rides generated by the engine | Unit tests | Do not validate the physics |

### Protocol

- Physics: estimate CdA and rolling resistance (and mass if unknown) on part of the rides, measure the error on the others, preferably the most recent. Mass and coefficients are hard to separate: report this uncertainty.
- Deep learning: split training, validation and test by rider, to avoid leakage.
- Demo: fictional beginner, amateur and expert profiles on well-known routes.
- Publish error metrics and the comparison with baselines in the README.

## Constraints and limitations

- **Strava**: no data from its API in AI, neither for training nor at runtime ([API policy](https://www.strava.com/legal/api_policy), as reported by [third-party sources](https://aifitnessapi.com/integrate/strava-api)). No integration in this project without confirmation from Strava.
- **Privacy**: trim the start and end of published tracks to hide homes. Ask for written consent for files given by friends or family.
- **Licenses**: check each dataset before redistributing it. The repository contains download scripts, not the data.
- **Honesty**: the recommended strategies have not been tested on the road, and the README must say so.

### Open questions

- [x] Is Fister enough to validate M2? Yes for volume: the audit finds 131 to 594 qualifying rides per athlete (threshold 30). Athletes 1 and 4 ride mountain bikes; prefer athletes 2 and 3 for road physics.
- [x] Hosting of the public demo: Vercel (decided).
- [ ] Target role (ML, AI engineering, software): not decided yet. M5 remains a bonus, to be decided after M4.
