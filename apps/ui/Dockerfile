# Build context is the repo root (needed for the uv workspace + uv.lock)
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
COPY apps/api/pyproject.toml apps/api/README.md apps/api/
COPY apps/ui/pyproject.toml apps/ui/
RUN uv sync --frozen --package ui --no-install-project

COPY apps/ui apps/ui

EXPOSE 8501

CMD ["streamlit", "run", "apps/ui/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.runOnSave=true", "--server.fileWatcherType=poll"]
