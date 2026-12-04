FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" TRSENT_WEB=/app/web
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project --no-dev --extra api
COPY src ./src
COPY web ./web
RUN uv sync --locked --no-dev --extra api
RUN useradd --uid 10001 app
USER app
EXPOSE 8000
CMD ["uvicorn", "trsent.api:app", "--host", "0.0.0.0", "--port", "8000"]
