# syntax=docker/dockerfile:1.7
#
# Two stages: `build` resolves the locked dependencies with uv and installs the app into a
# virtualenv; `runtime` copies only that virtualenv plus the files the app reads at run
# time (migrations, demo samples and their recorded responses). No compiler, no uv, no
# tests, no dev dependencies, no .env in the final image. Runs as an unprivileged user.
#
#   docker build -t tally-recon .
#   docker run --rm -p 8000:8000 --env-file .env tally-recon

ARG PYTHON_IMAGE=python:3.12-slim-bookworm

# --------------------------------------------------------------------------- #
FROM ${PYTHON_IMAGE} AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /src
# Dependencies first: this layer is reused until uv.lock changes.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Then the app itself, installed as a regular (non-editable) package.
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# --------------------------------------------------------------------------- #
FROM ${PYTHON_IMAGE} AS runtime

# Tesseract reads photos and scans (English and page-orientation data are included).
RUN apt-get update \
 && apt-get install --yes --no-install-recommends tesseract-ocr tesseract-ocr-eng tesseract-ocr-osd \
 && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

COPY --from=build /opt/venv /opt/venv

WORKDIR /app
COPY --chown=root:root alembic.ini ./
COPY --chown=root:root migrations ./migrations
COPY --chown=root:root data/demo ./data/demo
COPY --chown=root:root data/demo_cache ./data/demo_cache
COPY --chown=root:root --chmod=0755 docker/entrypoint.sh /usr/local/bin/entrypoint

# The app writes nothing to its own directory (state lives in PostgreSQL); /app/var exists
# only for a local SQLite run and is the one writable path.
RUN mkdir -p /app/var && chown app:app /app/var

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    APP_ENV=production \
    HOST=0.0.0.0 \
    PORT=8000

USER app:app
EXPOSE 8000

# Render ignores Docker health checks and uses healthCheckPath; this one is for `docker run`.
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/healthz', timeout=2)"]

ENTRYPOINT ["entrypoint"]
CMD ["serve"]
