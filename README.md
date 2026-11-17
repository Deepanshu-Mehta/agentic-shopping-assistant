# AiEng

A small multi-provider LLM chat app, split into a FastAPI backend and a Streamlit UI.
Supports OpenAI, Groq and Google Gemini behind one `/chat` endpoint.

## Structure

```
apps/
  api/   FastAPI backend (uv workspace member)
    src/api/
      app.py      routes: /health, /models, /chat
      llm.py      provider-specific LLM calls
      schemas.py  request/response models
      core/config.py  settings loaded from env / .env
  ui/    Streamlit chat UI (talks to the API over HTTP)
notebooks/        API experiments
docker-compose.yml, Makefile
```

## Setup

1. Copy the env template and add your keys:
   ```bash
   cp .env.example .env
   ```
   Keys: `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY` (only the providers you use are required).

2. Run with Docker (recommended):
   ```bash
   make up
   ```
   - UI: http://localhost:8501
   - API docs: http://localhost:8000/docs

   Source folders are bind-mounted, so local edits reload automatically
   (uvicorn `--reload` for the API, Streamlit run-on-save for the UI).

### Without Docker

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync --all-packages
uv run --package api uvicorn api.app:app --reload --app-dir apps/api/src
API_URL=http://localhost:8000 uv run --package ui streamlit run apps/ui/app.py
```

## API

| Method | Path      | Description                    |
|--------|-----------|--------------------------------|
| GET    | `/health` | Liveness check                 |
| GET    | `/models` | Available providers and models |
| POST   | `/chat`   | Send a conversation, get a reply |

```json
POST /chat
{
  "provider": "Groq",
  "model_name": "openai/gpt-oss-20b",
  "messages": [{"role": "user", "content": "Hello"}],
  "max_tokens": 500
}
```

Errors: `400` missing API key, `422` invalid request, `502` provider failure.

## Make targets

`make up` · `make run` · `make down` · `make restart` · `make logs` · `make logs-api` · `make logs-ui` · `make shell-api` · `make shell-ui` · `make clean`

To add a model, edit `MODELS` in `apps/api/src/api/llm.py`.
