# AiEng

A small multi-provider LLM chat app, split into a FastAPI backend and a Streamlit UI.
Supports OpenAI, Groq and Google Gemini behind one `/chat` endpoint.

It is also the groundwork for a RAG pipeline over the Amazon Reviews 2023 Electronics dataset:
Gemini embeddings stored in a local Qdrant vector database.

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
notebooks/
  pre/            LLM API experiments
  week1-RAG/
    01-explore-amazon-dataset.ipynb  explore and sample the Electronics data
    02-RAG_Preprocessing_Amazon.ipynb  embed items (Gemini) and load them into Qdrant
    03-RAG_pipeline.ipynb  retrieve -> build prompt -> generate answer
data/             datasets (git-ignored, see "Dataset")
qdrant_storage/   Qdrant data (git-ignored, created on first run)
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
   - Qdrant dashboard: http://localhost:6333/dashboard (REST `6333`, gRPC `6334`)

   Source folders are bind-mounted, so local edits reload automatically
   (uvicorn `--reload` for the API, Streamlit run-on-save for the UI).

### Without Docker

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync --all-packages
uv run --package api uvicorn api.app:app --reload --app-dir apps/api/src
API_URL=http://localhost:8000 uv run --package ui streamlit run apps/ui/app.py
```

## Dataset

The RAG work uses the [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) **Electronics**
category (43.9M reviews, 1.6M items). The files are large (about 6.5 GB reviews, 1.3 GB metadata) and
are not committed. Download them into `data/`:

```bash
mkdir -p data
B=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw
curl -fL -C - -o data/Electronics.jsonl.gz      $B/review_categories/Electronics.jsonl.gz
curl -fL -C - -o data/meta_Electronics.jsonl.gz $B/meta_categories/meta_Electronics.jsonl.gz
```

Both are JSONL; stream them (`gzip.open(..., "rt")`) instead of extracting. Reviews link to items
through `parent_asin`. The notebooks work on a small sampled subset.

## Vector database (Qdrant)

```bash
make qdrant        # start only Qdrant
make qdrant-down   # stop it
make logs-qdrant
```

From a notebook on your machine use `http://localhost:6333`; from another container use
`http://qdrant:6333`. Embeddings come from `gemini-embedding-001` (needs `GEMINI_API_KEY`).

## RAG pipeline

`notebooks/week1-RAG/03-RAG_pipeline.ipynb` answers questions about the product catalog:

1. **Retrieve:** embed the question with `gemini-embedding-001` and fetch the top-k similar items from Qdrant
   (collection `Amazon_items_collection-00`, cosine distance, 3072 dimensions).
2. **Build prompt:** format the retrieved items (ID, rating, description) and the question into a
   shopping-assistant prompt that answers from the retrieved products only.
3. **Generate:** send the prompt to `gemini-3.5-flash`.

Run order: start Qdrant (`make qdrant`), run notebook 02 to embed and upsert the items, then notebook 03.
Define the helper functions before calling `rag_pipeline`, and don't reuse a function's name for its result
(for example `retrieve_data = retrieve_data(...)` replaces the function).

Known limitation: most items have an empty `description`, so embeddings and prompts are better built from
`title` + `features` + `description`.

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

`make up` · `make run` · `make down` · `make restart` · `make logs` · `make logs-api` · `make logs-ui` · `make shell-api` · `make shell-ui` · `make qdrant` · `make qdrant-down` · `make logs-qdrant` · `make clean`

To add a model, edit `MODELS` in `apps/api/src/api/llm.py`.
