# Reproducible test environment for the Paceptron core engine.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install dependencies first to benefit from layer caching.
COPY pyproject.toml uv.lock .python-version ./
COPY core/pyproject.toml core/README.md core/
RUN uv sync --frozen --no-install-workspace

COPY core/ core/
COPY tests/ tests/
COPY scripts/ scripts/
COPY data/ data/
RUN uv sync --frozen

CMD ["uv", "run", "--frozen", "pytest", "--cov=paceptron"]
