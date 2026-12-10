# One image, several entrypoints (PLAN.md §10):
#   docker run IMAGE                      -> dnd serve (the API and web UI on port 8000)
#   docker run IMAGE db upgrade           -> migrations (a one-off job)
#   docker run IMAGE ingest run           -> crawl the wiki and update the index (the scheduled job)
#   docker run IMAGE ingest import        -> load the bundled snapshot (offline seeding), then `ingest index`
# The embedding model is baked in, so containers start without a 440 MB download and need no Hugging Face access.

# ---------- web UI ----------
FROM node:25-trixie-slim AS web
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
# vite.config.ts writes the bundle to ../src/dnd_search/web/dist
RUN npm run build

# ---------- Python deps, project and embedding model ----------
FROM ghcr.io/astral-sh/uv:python3.15-trixie-slim AS build
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/app/models
# A compiler for the few dependencies without Python 3.15 wheels on every platform (e.g. zstandard on arm64).
# Only in this stage: the runtime image has no compiler.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
# Dependencies first: this layer is reused until uv.lock changes. --no-default-groups leaves out dev and notebook.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project

# The model only changes when EMBED_MODEL does, so it sits before the source code.
ARG EMBED_MODEL=BAAI/bge-base-en-v1.5
RUN .venv/bin/python -c "from sentence_transformers import SentenceTransformer as S; S('${EMBED_MODEL}', device='cpu')"

COPY src ./src
# Installed in editable mode, so config.PROJECT_ROOT is /app and the snapshot path data/snapshot/ resolves.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups

# ---------- runtime ----------
FROM python:3.15-slim-trixie
# Debian security fixes newer than the base image, and no pip: the app runs from /app/.venv, and pip's
# vendored libraries (msgpack, urllib3, pkg_resources) are otherwise the image's main scanner findings.
RUN apt-get update && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip uninstall -y pip \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /app /app
COPY --from=web /build/src/dnd_search/web/dist /app/src/dnd_search/web/dist
COPY data/snapshot /app/data/snapshot
ARG EMBED_MODEL=BAAI/bge-base-en-v1.5
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/models \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    LOCAL_EMBED_MODEL=${EMBED_MODEL} \
    LOCAL_EMBED_DEVICE=cpu
USER 10001
EXPOSE 8000
ENTRYPOINT ["dnd"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
