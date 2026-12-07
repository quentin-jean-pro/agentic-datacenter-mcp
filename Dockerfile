FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
ENV DCAGENT_HOST=0.0.0.0 DCAGENT_PORT=8000
EXPOSE 8000
# Tokens must be provided at runtime: -e DCAGENT_TOKENS=...
CMD ["uv", "run", "--no-sync", "dcagent-mcp"]
