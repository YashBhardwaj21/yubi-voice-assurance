# syntax=docker/dockerfile:1.7

FROM python:3.12.7-slim@sha256:60d9996b6a8a3689d36db740b49f4327be3be09a21122bd02fb8895abb38b50d AS builder

COPY --from=ghcr.io/astral-sh/uv:0.8.15@sha256:a5727064a0de127bdb7c9d3c1383f3a9ac307d9f2d8a391edc7896c54289ced0 \
    /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PYTHONDONTWRITEBYTECODE=1

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-build

COPY src/ ./src/
RUN uv sync --locked --no-dev --no-editable \
    && python -m compileall -q src

FROM python:3.12.7-slim@sha256:60d9996b6a8a3689d36db740b49f4327be3be09a21122bd02fb8895abb38b50d AS runtime

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    TZ=UTC \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    YVAP_PROFILE=local

COPY --from=builder --chown=0:0 /app/.venv /app/.venv
COPY --from=builder --chown=0:0 /app/src /app/src

RUN groupadd --gid 10001 yvap \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin yvap \
    && install -d -o 10001 -g 10001 -m 0770 /app/artifacts /app/runtime_state \
    && chmod -R a-w /app/src /app/.venv

USER 10001:10001

CMD ["python", "-m", "src.adapters.inbound.cli", "run"]
