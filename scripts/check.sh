#!/usr/bin/env bash
# Every check CI runs, in the same order. Run before committing: scripts/check.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> Lint" && uv run ruff check .
echo "==> Formatting" && uv run ruff format --check .
echo "==> Types" && uv run mypy
echo "==> Restricted data" && uv run python scripts/check_data.py
echo "==> Tests" && uv run pytest --cov=paceptron --cov-report=term-missing
