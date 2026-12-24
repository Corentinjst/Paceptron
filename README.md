# Paceptron

[![CI](https://github.com/Corentinjst/Paceptron/actions/workflows/ci.yml/badge.svg)](https://github.com/Corentinjst/Paceptron/actions/workflows/ci.yml)

Paceptron (pace + perceptron) computes the most efficient effort distribution for a cyclist
over a GPX route and shows it on a map.

> Work in progress: only the project foundation (milestone M0) is in place.

## Requirements

- [uv](https://docs.astral.sh/uv/) (installs Python 3.12 automatically)
- Docker (optional, for the reproducible test image)

## Development

```bash
uv sync                          # install dependencies
uv run ruff check .              # lint
uv run ruff format .             # format
uv run mypy core tests           # type-check (strict)
uv run pytest --cov=paceptron    # run tests with coverage
```

### Docker test image

```bash
docker build -t paceptron-test .
docker run --rm paceptron-test
```

## Repository layout

```
core/    pacing engine (Python package `paceptron`)
tests/   test suite
```

## License

No license is granted: all rights reserved. The code is public for portfolio purposes only.
