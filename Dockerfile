# Multi-stage image for the healthcare-rag application wheel.
#
# Stage 1 builds the project with uv from the locked uv.lock (never resolves
# floating versions) and installs it non-editable into a dedicated venv. The
# hatchling wheel force-includes the corpus (corpus/, evals files),
# so the runtime image carries everything the app needs and mounts nothing
# from the host.
#
# Stage 2 is a minimal python:3.12-slim runtime: venv only, non-root user,
# no dev tools, no source checkout, healthcheck.

# syntax=docker/dockerfile:1.7

# The astral uv image is distroless (no shell); copy the static uv binary into
# a python-based builder stage.
FROM python:3.12-slim-bookworm@sha256:a116514e19457bcb7af7efe9c3dd0b9b71e85b317694e7882a1c52aa15a78134 AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy
# The venv is created at its FINAL runtime path (/app/.venv) so console-script
# shebangs survive the stage copy verbatim.
WORKDIR /app

# The corpus and eval files are force-included into the wheel by
# pyproject.toml [tool.hatch.build.targets.wheel.force-include]; they must be
# present in the build context for the wheel to be self-contained.
COPY pyproject.toml uv.lock README.md ./
COPY src/ src/
COPY evals/ evals/
COPY corpus/ corpus/

RUN uv sync --locked --no-dev --no-editable --python 3.12

FROM python:3.12-slim-bookworm@sha256:a116514e19457bcb7af7efe9c3dd0b9b71e85b317694e7882a1c52aa15a78134 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}"

COPY --from=builder /app/.venv /app/.venv
COPY scripts/docker/app-healthcheck.sh /usr/local/bin/app-healthcheck.sh

# Non-root runtime user (uid 10001). The app never writes to its install
# tree; /app is read-only in the demo profile.
RUN useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin app \
    && chmod 0755 /usr/local/bin/app-healthcheck.sh \
    && chown -R app:app /app

WORKDIR /app
USER app

# Fail-closed readiness: `healthcare-rag doctor` exits 0 even when the corpus
# is missing, so the healthcheck gates on the JSON payload's derived
# `readiness.ready` instead — for the semantic product profile that means the
# corpus AND the live Weaviate/embedding/reranker stack.
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD ["/usr/local/bin/app-healthcheck.sh"]

# The OpenAI-compatible transport (healthcare-rag-http) is the container's
# long-running process; compose overrides CMD below. The interactive CLI
# remains the default for plain `docker run` without a command.
CMD ["healthcare-rag"]
