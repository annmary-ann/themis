# syntax=docker/dockerfile:1
# Themis as one container for a free Hugging Face Space (CPU basic: 2 vCPU, 16 GB RAM), #31.
# Postgres + pgvector, Ollama with qwen2.5:3b, the API and the page, all inside; the corpus
# snapshot is restored at build time, so the Space starts in seconds and costs nothing.
#
#   Space:  this file + README.md in a Docker Space (see deploy/huggingface/README.md)
#   Local:  docker build --build-context themis=. -f deploy/huggingface/Dockerfile \
#               -t themis-space deploy/huggingface
#           docker run --rm -p 7860:7860 themis-space        # http://localhost:7860

ARG THEMIS_REF=v1.0.0

# ---- the source: the public repo at a tag (override with --build-context themis=.) ----
FROM alpine/git:2.47.1 AS themis-git
ARG THEMIS_REF
RUN git clone --depth 1 --branch "${THEMIS_REF}" https://github.com/annmary-ann/themis /themis

FROM scratch AS themis
COPY --from=themis-git /themis /

# ---- Python environment, as in the main Dockerfile ----
FROM ghcr.io/astral-sh/uv:0.5.11-python3.12-bookworm-slim AS build
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY --from=themis pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY --from=themis src ./src
RUN uv sync --locked --no-dev

# The Ollama version every eval in docs/results.md ran on. Its GPU libraries (CUDA, MLX,
# Vulkan: 4.4 GB) are dropped here, in their own stage, so they never reach the image.
FROM ollama/ollama:0.40.21 AS ollama
RUN rm -rf /usr/lib/ollama/cuda_* /usr/lib/ollama/mlx_* /usr/lib/ollama/vulkan \
    /usr/lib/ollama/include

# Empty by default; `--build-context snapshot=./snapshot` supplies a local corpus dump instead
# of downloading it (for testing before a release is public).
FROM scratch AS snapshot

# ---- runtime ----
FROM python:3.12-slim-bookworm
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates gnupg \
    && curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc \
       | gpg --dearmor -o /usr/share/keyrings/pgdg.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/pgdg.gpg] http://apt.postgresql.org/pub/repos/apt bookworm-pgdg main" \
       > /etc/apt/sources.list.d/pgdg.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends postgresql-16 postgresql-16-pgvector \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama

# Spaces run as uid 1000.
RUN useradd --create-home --uid 1000 themis

# The language model first, so a change to the code or the data doesn't download it again.
ENV OLLAMA_MODELS=/home/themis/ollama \
    OLLAMA_HOST=127.0.0.1:11434 \
    THEMIS_LLM_MODEL=qwen2.5:3b
USER themis
RUN set -eu; ollama serve >/tmp/ollama.log 2>&1 & pid=$!; \
    until ollama list >/dev/null 2>&1; do sleep 1; done; \
    ollama pull "$THEMIS_LLM_MODEL"; kill "$pid"
USER root

WORKDIR /app
COPY --from=build --chown=themis:themis /app /app
COPY --from=themis --chown=themis:themis alembic.ini ./
COPY --from=themis --chown=themis:themis migrations ./migrations
COPY --from=themis --chown=themis:themis compose.yaml ./
COPY --chown=themis:themis start.sh build-data.sh ./
COPY --from=snapshot --chown=themis:themis . /tmp/snapshot/
USER themis

ENV PATH="/app/.venv/bin:/usr/lib/postgresql/16/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PGDATA=/home/themis/pgdata \
    THEMIS_DATABASE_URL=postgresql://themis@127.0.0.1:5432/themis \
    THEMIS_DATA_DIR=/home/themis/data \
    THEMIS_OLLAMA_URL=http://127.0.0.1:11434 \
    THEMIS_LLM_TIMEOUT_S=300 \
    THEMIS_API_ASK_TIMEOUT_S=900 \
    THEMIS_API_ASK_PER_MINUTE=2 \
    THEMIS_API_READS_PER_MINUTE=60 \
    FORWARDED_ALLOW_IPS=*

# Database (snapshot restored and migrated) and the three small local models, baked into
# the image with the language model above: 4.2 GB in all, built once by the Space.
RUN sh build-data.sh

EXPOSE 7860
CMD ["sh", "start.sh"]
