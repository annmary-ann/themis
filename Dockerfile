# syntax=docker/dockerfile:1

# ---- build: resolve and install dependencies with uv ----
FROM ghcr.io/astral-sh/uv:0.5.11-python3.12-bookworm-slim AS build
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Dependencies first, so code changes don't invalidate this layer.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# ---- runtime: slim image, non-root user ----
FROM python:3.12-slim-bookworm AS runtime
RUN useradd --create-home --uid 1000 themis \
    && mkdir -p /app/data \
    && chown themis:themis /app/data
WORKDIR /app
COPY --from=build --chown=themis:themis /app /app
COPY --chown=themis:themis alembic.ini ./
COPY --chown=themis:themis migrations ./migrations
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
USER themis
EXPOSE 8000
CMD ["themis", "serve", "--host", "0.0.0.0", "--port", "8000"]
