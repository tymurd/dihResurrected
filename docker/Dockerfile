FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev

FROM python:3.12-slim
RUN useradd -m -u 1000 bot
WORKDIR /app
COPY --from=build /app /app
COPY prompts ./prompts
ENV PATH="/app/.venv/bin:$PATH" DATA_DIR=/app/data
USER bot
ENTRYPOINT ["dihresurrected"]
