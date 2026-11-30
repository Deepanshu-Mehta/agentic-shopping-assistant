# AiEng

A product-search assistant over the Amazon Reviews 2023 Electronics dataset, split into a FastAPI
backend and a Streamlit UI. Questions are matched against products in a local Qdrant vector database
(hybrid search + Cohere rerank) and answered by Gemini from the retrieved products only.

It answers in two ways:

- **RAG** (`/rag/chat`): one search, one answer.
- **Agent** (`/agent/chat`): a LangGraph agent that first routes the question, then searches the catalog
  as many times as it needs before answering.

The API also keeps a generic multi-provider `/chat` endpoint (OpenAI, Groq, Gemini).

## Structure

```
apps/
  api/   FastAPI backend (uv workspace member)
    src/api/
      app.py      app setup, /health, /models, /chat
      llm.py      provider-specific LLM calls
      schemas.py  models for /chat
      agents/rag.py   RAG pipeline: embed, retrieve, build prompt, generate
      agents/graph.py   LangGraph agent: intent router + ReAct loop over the retrieval tool
      agents/tools.py   tools the agent can call (get_formatted_item_context)
      agents/prompts/rag.yaml   versioned RAG prompt (Jinja template)
      agents/prompts/agent.yaml, intent_router.yaml   versioned agent and router prompts
      agents/utils/prompt_management.py   load + render prompts from YAML
      agents/utils/utils.py   tool descriptions and Gemini helpers for the agent
      api/endpoints.py   POST /rag/chat
      api/agents.py      POST /agent/chat
      api/models.py      RAG and agent request/response models
      api/middlewares.py request logging + unique request ID
      ingest.py   embed products from a JSONL file into Qdrant
      core/config.py  settings loaded from env / .env
  ui/    Streamlit product assistant (calls /agent/chat or /rag/chat over HTTP)
notebooks/
  pre/            LLM API experiments
  week1-RAG/
    01-explore-amazon-dataset.ipynb  explore and sample the Electronics data
    02-RAG_Preprocessing_Amazon.ipynb  embed items (Gemini) and load them into Qdrant
    03-RAG_pipeline.ipynb  retrieve -> build prompt -> generate answer
  week2/
    01/02-Structured-Outputs.ipynb  instructor + pydantic answers with product references
    03-Hybrid-Search.ipynb  hybrid collection (Gemini dense + BM25 sparse), RRF search
    04-Reranking.ipynb      rerank hybrid results with Cohere
    05-Prompt-Versioning.ipynb  prompts as Jinja templates in YAML files
  week3/
    01-Langraph.ipynb         LangGraph basics: state, tool node, ReAct loop
    02-Query-Rewriting.ipynb  query expansion, sequential vs parallel retrieval (Send)
    03-Router.ipynb           intent router in front of the parallel RAG graph
    04-Agent-SingleTurn.ipynb intent router + ReAct agent (ported to agents/graph.py)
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
   The RAG assistant and the agent need `GEMINI_API_KEY`; `COHERE_API_KEY` enables reranking (without it the hybrid order is used).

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

The assistant answers questions about the product catalog (`apps/api/src/api/agents/rag.py`):

1. **Hybrid search:** Qdrant runs two searches over the collection `Amazon-items-collection-01-hybrid-search`
   and merges them with Reciprocal Rank Fusion (RRF), returning 20 candidates:
   - dense: the question's `gemini-embedding-001` embedding (3072 dims, cosine), which matches on meaning;
   - sparse: BM25 keyword weights (`Qdrant/bm25` via fastembed, IDF in Qdrant), which matches exact words, brands
     and model numbers.
2. **Rerank:** Cohere `rerank-v4.0-pro` reads the question with each candidate and keeps the best `top_k`
   (default 5). Without `COHERE_API_KEY`, or if Cohere fails, the hybrid order is kept.
3. **Build prompt:** format the retrieved items (ID, rating, description) and the question into a
   shopping-assistant prompt that answers from the retrieved products only.
4. **Generate:** send the prompt to `gemini-3.5-flash` with a structured output schema (via
   [instructor](https://python.useinstructor.com)). The model returns `answer` plus `references`: the IDs of the
   products it used, each with a short description. References to products that were not retrieved are dropped,
   and rating, price and image are added from Qdrant. See `notebooks/week2/` for the step-by-step version.

Run order: start Qdrant (`make qdrant`), load the products, then ask questions at `POST /rag/chat`.
To load products without the notebook (creates the hybrid collection if needed; point IDs are line numbers, so
re-running updates the same points):

```bash
uv run --package api python -m api.ingest data/meta_Electronics_2022_2023_with_Category_rating_100_sample_1000.jsonl
```

Retrieval settings live in `apps/api/src/api/core/config.py` (`QDRANT_COLLECTION`, `PREFETCH_K`,
`RERANK_CANDIDATES`, `RERANK_MODEL`) and can be overridden from `.env`. The BM25 model is baked into the API image.

Inside Docker the API reaches Qdrant at `http://qdrant:6333` (set through `QDRANT_URL` in `docker-compose.yml`).
Define the helper functions before calling `rag_pipeline`, and don't reuse a function's name for its result
(for example `retrieve_data = retrieve_data(...)` replaces the function).

Product text: most items have an empty `description`, so the stored `description` is built from
`title` + `features`.

## Agent (LangGraph)

The agent (`apps/api/src/api/agents/graph.py`, built in `notebooks/week3/04-Agent-SingleTurn.ipynb`) is a
LangGraph graph:

```
START -> intent_router_node --(relevant / mixed)--> agent_node <--> tool_node
                             \--(not relevant)--> END     agent_node --(final answer)--> END
```

1. **Intent router:** one Gemini call splits the question into the part about products in stock and
   everything else. A question with no product part (or one too vague to search for) ends here with a
   clarifying reply and no search. For a mixed question ("a laptop charger and a joke") only the product
   part goes on, and a short note about the rest is added to the end of the answer.
2. **Agent (ReAct):** Gemini decides which tool calls to make, possibly several in one turn (for example one
   search per product in "earphones and a laptop charger"). The tools run, their results go back to the
   agent, and it repeats until it answers. It makes at most 4 agent LLM calls; on the last one it must answer
   with what it has.
3. **Tool:** `get_formatted_item_context(query, top_k)` in `agents/tools.py` runs the same hybrid search and
   rerank as the RAG pipeline (`top_k` is kept between 1 and 20). The LLM sees the tool's name, type hints and
   docstring (read by `get_tool_description`), so keep them accurate when adding a tool to `TOOLS`.
4. **References:** only products that a tool actually returned are kept, and rating, price and image are
   added from Qdrant, so the answer has the same shape as `/rag/chat`.

Gemini through instructor only accepts `user` and `model` roles and can't fill a free-form `dict`, so tool
arguments come back as a JSON string that is validated (invalid JSON is sent back to the LLM to fix). The
helpers for this live in `agents/utils/utils.py` (a copy of `notebooks/week3/utils/utils.py`).

The other week-3 notebooks (query expansion with parallel retrieval, and a router in front of it) are
experiments that the agent replaces; they are not part of the app.

## Prompts

Prompts are not hard-coded in Python. Each one is a Jinja template in a YAML file under
`apps/api/src/api/agents/prompts/`, with a `metadata` block for its name and version:

```yaml
metadata:
  name: RAG Prompt
  version: 1.0.0
prompts:
  rag: |
    ...
    Context:
    {{ preprocessed_context }}

    Question:
    {{ question }}
```

The prompts are `rag.yaml` (RAG answer), `intent_router.yaml` and `agent.yaml` (agent). `build_prompt` loads the
RAG one with `prompt_template_config("rag.yaml", "rag")` and renders it. A missing variable raises
an error. The file is read on every request, so edits apply without a restart. Bump `version` when you change a
prompt: it is recorded on the `build_prompt` step (and the agent's `route_user_intent` / `agent_llm` steps) in LangSmith and in eval experiment metadata (`prompt_version`),
so you can compare prompt versions.

## Tracing and evals (LangSmith)

The RAG pipeline is traced with [LangSmith](https://smith.langchain.com). Each `/rag/chat` call is one trace
(`rag_pipeline`) with a step per stage: embedding, hybrid retrieval, rerank, prompt, generation. Traces carry the embedding
model and vector size, Gemini token usage, and the same `request_id` that appears in the logs and the response.

Each `/agent/chat` call is one trace (`agent_pipeline`) with a step per graph node: the router's LLM call, each
agent LLM call, and each tool call with its retrieval and rerank steps, plus the `request_id`.

Set these in `.env` (a Tracing Only key is enough to send traces):

```
LANGSMITH_API_KEY=...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=ai-eng
```

`rag_pipeline` returns `question`, `answer`, `references`, `retrieved_context_ids`, `retrieved_context`,
`retrieved_context_ratings`, `retrieved_context_prices`, `retrieved_context_images`, `similarity_scores` (RRF)
and `rerank_scores` (Cohere),
so evals can score retrieval and answers from the trace output. The HTTP API returns `request_id`, `answer`
and `references`.

Evals run the pipeline over the LangSmith dataset `rag_evaluation_dataset` and score it with ragas
(faithfulness, response relevancy, ID-based context precision and recall), judged by `gpt-4.1-mini`.
They need `GEMINI_API_KEY`, `OPENAI_API_KEY` and a LangSmith Personal Access Token in `.env`:

```bash
make eval          # full dataset, results uploaded as a LangSmith experiment
make eval-quick    # first 10 examples, nothing uploaded
make eval ARGS="--top-k 10 --experiment-prefix rag-top10"
```

## API

| Method | Path      | Description                    |
|--------|-----------|--------------------------------|
| GET    | `/health` | Liveness check                 |
| GET    | `/models` | Available providers and models |
| POST   | `/chat`   | Send a conversation, get a reply |
| POST   | `/rag/chat` | Ask a question about the products; returns `request_id`, `answer` and `references` |
| POST   | `/agent/chat` | Same answer shape, from the agent; also returns `question_relevant` and `iterations` |

```json
POST /chat
{
  "provider": "Groq",
  "model_name": "openai/gpt-oss-20b",
  "messages": [{"role": "user", "content": "Hello"}],
  "max_tokens": 500
}
```

```json
POST /rag/chat
{ "question": "What charging cables do you have?", "top_k": 5 }

-> {
  "request_id": "f4e1601c...",
  "answer": "Here are the charging cables available: ...",
  "references": [
    { "id": "B0...", "description": "Short summary with the product name", "rating": 4.5, "price": 12.99, "image": "https://..." }
  ]
}
```

```json
POST /agent/chat
{ "question": "Suggest a laptop charger and tell me a joke" }

-> {
  "request_id": "...",
  "answer": "Here are the laptop chargers available: ...\n\nI can't tell jokes, as I can only help with products in stock.",
  "references": [ { "id": "B0...", "description": "...", "rating": 4.6, "price": 55.99, "image": "https://..." } ],
  "question_relevant": true,
  "iterations": 2
}
```

`question_relevant` is `false` when no part of the question was about products in stock (the answer is then
a clarification); `iterations` is the number of agent LLM calls. See "Agent (LangGraph)" above.

The UI shows the answer and a card per referenced product. Pick **Agent** or **RAG** in the sidebar.

Every request gets a unique ID (logged by the middleware and returned by `/rag/chat` and `/agent/chat`).

Errors: `400` missing API key, `422` invalid request, `502` provider failure.

## Make targets

`make up` · `make run` · `make down` · `make restart` · `make logs` · `make logs-api` · `make logs-ui` · `make shell-api` · `make shell-ui` · `make qdrant` · `make qdrant-down` · `make logs-qdrant` · `make eval` · `make eval-quick` · `make clean`

To add a model, edit `MODELS` in `apps/api/src/api/llm.py`.
