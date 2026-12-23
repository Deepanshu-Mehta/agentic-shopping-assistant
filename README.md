<div align="center">

# 🛒 Agentic Shopping Assistant

**A multi-turn shopping assistant over an Amazon Electronics catalog,
built with hybrid retrieval, reranking and a LangGraph agent.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C?logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-hybrid%20search-DC244C)
![Gemini](https://img.shields.io/badge/Gemini-3.5%20Flash-8E75B2?logo=googlegemini&logoColor=white)
![Postgres](https://img.shields.io/badge/Postgres-16-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)

<img src="docs/images/ui-conversation.png" alt="Follow-up question answered from the earlier search results" width="900">

<sub>A follow-up ("Which of them is the cheapest?") answered from the products found in the previous turn.</sub>

</div>

---

## Contents

- [Highlights](#highlights)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Quick start](#quick-start)
- [Loading the catalog](#loading-the-catalog)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Observability and evaluation](#observability-and-evaluation)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Notebooks](#notebooks)
- [Make targets](#make-targets)
- [Limitations and next steps](#limitations-and-next-steps)

## Highlights

- **Multi-turn agent:** a LangGraph graph with an **intent router** and a **ReAct** tool loop. Conversations are
  saved in Postgres per `thread_id`, so follow-ups like *"which of them is cheapest?"* just work.
- **Intent routing:** off-topic questions get a polite clarification without a search; mixed questions
  (*"a laptop charger and a joke"*) answer the product part and add a short note about the rest.
- **Hybrid retrieval:** dense Gemini embeddings plus sparse BM25 in Qdrant, fused with Reciprocal Rank Fusion,
  then reranked by Cohere.
- **Customer reviews:** a second tool searches 30.9k reviews, filtered to the products the agent found, so it can
  answer *"what do customers complain about?"* from what reviewers actually wrote.
- **User feedback:** thumbs up/down and a comment under every agent answer, saved on that answer's LangSmith
  trace (the intent router records each turn's trace ID), so low-rated answers can be found and debugged.
- **Grounded answers:** structured outputs (instructor + pydantic). Every referenced product must come from
  a search result, so invented IDs are dropped, and each reference gets its rating, price and image for the UI.
- **Prompts as versioned YAML:** Jinja templates with version metadata, recorded on every trace.
- **Observability and evals:** LangSmith tracing (token usage, prompt versions, request and thread IDs) and
  ragas evaluation on a LangSmith dataset.
- **Production-minded:** FastAPI with request IDs and clear error codes (400/422/502/503), Docker Compose for the
  whole stack, unit tests that need no API keys.

## Screenshots

| Intent router | Mixed question |
|:---:|:---:|
| <img src="docs/images/ui-intent-router.png" alt="Off-topic question gets a clarification" width="430"> | <img src="docs/images/ui-mixed-question.png" alt="Product part answered, note about the joke, product cards" width="430"> |
| An off-topic question gets a clarification with no search; the product question that follows is answered. | The product part is answered with product cards; *"I can't tell jokes…"* is added at the end. |

| User feedback |
|:---:|
| <img src="docs/images/ui-feedback.png" alt="Thumbs up/down and a comment box under an agent answer" width="510"> |
| Thumbs up/down and a comment under every agent answer, saved on that answer's LangSmith trace. |

<details>
<summary><b>API docs (Swagger UI)</b></summary>
<br>
<img src="docs/images/api-docs.png" alt="Product Assistant API docs" width="900">
</details>

## Architecture

```mermaid
flowchart TB
    user(["👤 User"]) --> ui["Streamlit UI<br/><sub>keeps thread_id · thumbs feedback</sub>"]
    ui -- "/agent/chat<br/>/rag/chat" --> api

    subgraph backend["API service (FastAPI)"]
        direction TB
        api["Routers<br/><sub>validation · errors</sub>"]
        api --> agent["LangGraph agent<br/><sub>intent router + ReAct loop</sub>"]
        api --> rag["RAG pipeline<br/><sub>one search, one answer</sub>"]
        agent --> tool["Agent tools<br/><sub>products · reviews</sub>"]
        tool --> retrieval["Product search<br/><sub>hybrid + rerank</sub>"]
        tool --> reviews["Review search<br/><sub>filtered by product</sub>"]
        rag --> retrieval
    end

    subgraph services["Data and model services"]
        direction LR
        gemini["Gemini<br/><sub>3.5 Flash · embeddings</sub>"]
        qdrant[("Qdrant<br/><sub>products · reviews</sub>")]
        cohere["Cohere<br/><sub>rerank-v4.0-pro</sub>"]
        postgres[("Postgres<br/><sub>conversation checkpoints</sub>")]
        langsmith["LangSmith<br/><sub>traces · feedback</sub>"]
    end

    agent --> gemini
    rag --> gemini
    retrieval --> qdrant
    retrieval --> cohere
    reviews --> qdrant
    agent <--> postgres
    backend -. traces, feedback .-> langsmith
```

### Agent graph

```mermaid
flowchart TD
    start(["START"]) --> router["intent_router_node<br/><sub>reads the conversation,<br/>rewrites follow-ups</sub>"]
    router -- "relevant / mixed" --> agent["agent_node<br/><sub>Gemini decides:<br/>tool calls or final answer</sub>"]
    router -- "not relevant<br/>(clarification)" --> stop(["END"])
    agent -- "tool calls" --> tools["tool_node<br/><sub>runs the searches</sub>"]
    tools -- "tool results" --> agent
    agent -- "final answer<br/>(or 4 LLM calls reached)" --> stop
```

### A conversation turn

```mermaid
sequenceDiagram
    autonumber
    participant UI as Streamlit UI
    participant API as FastAPI
    participant PG as Postgres
    participant R as Intent router
    participant A as Agent (ReAct)
    participant T as Tools

    UI->>API: POST /agent/chat {question, thread_id}
    API->>PG: load the thread's saved state
    API->>R: new question + recent turns
    R-->>API: standalone query (+ note for off-topic parts)
    loop until a final answer (max 4 LLM calls)
        API->>A: history + query + this turn's tool results
        A-->>API: tool calls, or the answer with references
        API->>T: product search, or review search for products found
        T-->>API: products (ID, rating, price, description) or reviews (product ID, stars, text)
    end
    API->>PG: save the turn
    API-->>UI: {answer, references, thread_id, trace_id}
    opt the user rates the answer
        UI->>API: POST /submit_feedback {trace_id, feedback_score, feedback_text}
        API-->>UI: {status: "recorded"}
    end
```

## How it works

### Retrieval

```mermaid
flowchart LR
    q["Query"] --> dense["Gemini embedding<br/><sub>3072-d, cosine</sub>"]
    q --> sparse["BM25<br/><sub>fastembed, IDF in Qdrant</sub>"]
    dense --> rrf["RRF fusion<br/><sub>20 candidates</sub>"]
    sparse --> rrf
    rrf --> rerank["Cohere rerank-v4.0-pro<br/><sub>keeps top_k</sub>"]
    rerank --> ctx["Formatted products<br/><sub>ID · rating · price · description</sub>"]
```

- **Dense** matching finds products by meaning; **sparse** (BM25) matching catches exact brands and model numbers.
- Without `COHERE_API_KEY`, or if Cohere fails, the hybrid order is kept, so the assistant still answers.
- The same functions (`agents/rag.py`) serve both the RAG endpoint and the agent's product tool.

**Reviews** live in their own collection: one point per review, with a dense Gemini vector and a `parent_asin`
payload index. `get_formatted_reviews_context(query, item_list)` searches only the reviews of the given product IDs,
so it always runs after a product search (or on products from earlier in the conversation). Each review line starts
with its product ID, like a product line, so the product cards keep working.

### Intent router

One Gemini call splits the latest question into the **product part** and **everything else**, using the last
5 turns of the conversation:

| Question | Result |
|---|---|
| "Recommend earbuds for running" | searched as is |
| "Which of them has the longest battery life?" (after earbuds were shown) | rewritten to a standalone query that names the earlier products |
| "A laptop charger and tell me a joke" | the charger is searched; *"I can't tell jokes…"* is added to the answer |
| "What's the weather in Delhi?" | no search; a clarification is the answer |

### ReAct agent

Gemini returns a structured `AgentResponse`: either **tool calls** or a **final answer with references**.
Several tool calls can run in one turn (one search per product in *"earphones and a laptop charger"*). The tools
run, their results go back to the agent, and it repeats until it answers. At most 4 agent LLM calls are made;
on the last one the agent must answer with what it has. A follow-up about products already shown is answered
from the earlier search results, without searching again.

Questions about what customers say take two tool steps: *"earbuds for running: what do customers complain about?"*
searches products, then the reviews of those products, then answers. A follow-up such as *"what do reviewers say
about the battery of the first one?"* goes straight to the review search with the earlier product ID.

Gemini-specific details are handled in `agents/utils/utils.py`. Tool arguments come back as a JSON string, which
is validated, and invalid JSON is sent back to the LLM to fix. Messages are mapped to Gemini's `user` and
`model` roles.

### Conversations

```mermaid
flowchart LR
    q1["Turn 1<br/><sub>no thread_id</sub>"] -- "new thread_id" --> s1[("checkpoint")]
    s1 --> q2["Turn 2<br/><sub>same thread_id</sub>"] --> s2[("checkpoint")]
    s2 --> q3["Turn 3<br/><sub>same thread_id</sub>"] --> s3[("checkpoint")]
```

- LangGraph's **Postgres checkpointer** saves the graph state after every step under the `thread_id`.
- Each request sends **only the new question**; earlier messages are loaded from Postgres.
- Per-turn values (iteration count, references) are reset at the start of every turn.
- The router and agent see the **last 5 whole turns**, which keeps prompts bounded in long conversations.
- LangSmith groups the traces of a conversation by `thread_id`.

### Prompts

Prompts live in `apps/api/src/api/agents/prompts/` as Jinja templates with version metadata, and are re-read on
every request, so edits apply without a restart:

| File | Used by | Version |
|---|---|---|
| `rag.yaml` | RAG answer | 1.0.0 |
| `intent_router.yaml` | intent router (with conversation history) | 1.1.0 |
| `agent.yaml` | ReAct agent | 1.1.0 |

The prompt name and version are recorded on each LLM step in LangSmith and in eval experiment metadata.

## Tech stack

| Layer | Technology |
|---|---|
| LLM | Google Gemini `gemini-3.5-flash` via [instructor](https://python.useinstructor.com) (structured outputs) |
| Embeddings | `gemini-embedding-001` (3072-d) + BM25 (`Qdrant/bm25`, fastembed) |
| Vector DB | Qdrant: hybrid collection, RRF fusion |
| Reranking | Cohere `rerank-v4.0-pro` |
| Agent | LangGraph: StateGraph, ToolNode, conditional edges, Postgres checkpointer |
| API | FastAPI + pydantic |
| UI | Streamlit |
| Conversation store | Postgres 16 (`langgraph-checkpoint-postgres`, psycopg 3 pool) |
| Observability / evals | LangSmith, ragas |
| Tooling | uv workspace, Docker Compose, Makefile, pytest, ruff |

## Quick start

**Prerequisites:** Docker, [uv](https://docs.astral.sh/uv/) (for local runs and ingestion), and API keys for
Gemini (required), Cohere (optional, enables reranking) and LangSmith (optional, tracing).

```bash
git clone https://github.com/Deepanshu-Mehta/agentic-shopping-assistant.git
cd agentic-shopping-assistant
cp .env.example .env          # add GEMINI_API_KEY and a POSTGRES_PASSWORD (any value),
                              # optionally COHERE_API_KEY and LANGSMITH_*
make up                       # builds and starts API, UI, Qdrant and Postgres
```

| Service | URL |
|---|---|
| UI | http://localhost:8501 |
| API docs | http://localhost:8000/docs |
| Qdrant dashboard | http://localhost:6333/dashboard |
| Postgres (conversations) | `localhost:5433`, database `langgraph_db` |

On first run, [load the catalog](#loading-the-catalog) into Qdrant. Source folders are bind-mounted, so edits
reload automatically (uvicorn `--reload` for the API, run-on-save for Streamlit).

<details>
<summary><b>Run without Docker</b></summary>

Requires Python 3.12+ and uv.

```bash
uv sync --all-packages
make qdrant postgres          # Qdrant for products, Postgres for conversations
uv run --package api uvicorn api.app:app --reload --app-dir apps/api/src
API_URL=http://localhost:8000 uv run --package ui streamlit run apps/ui/app.py
```
</details>

## Loading the catalog

The data comes from the [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) dataset, **Electronics**
category (43.9M reviews, 1.6M items). The files are large and not committed; download them into `data/`:

```bash
mkdir -p data
B=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw
curl -fL -C - -o data/Electronics.jsonl.gz      $B/review_categories/Electronics.jsonl.gz
curl -fL -C - -o data/meta_Electronics.jsonl.gz $B/meta_categories/meta_Electronics.jsonl.gz
```

`notebooks/week1-RAG/01-explore-amazon-dataset.ipynb` samples 1,000 products (2022–2023, 100+ ratings). Load them
into Qdrant with:

```bash
make qdrant
uv run --package api python -m api.ingest data/meta_Electronics_2022_2023_with_Category_rating_100_sample_1000.jsonl
```

This creates the hybrid collection (dense + sparse vectors and a `parent_asin` index) if needed. Point IDs are
line numbers, so re-running updates the same points. Product text is `title + features`, because most items have
an empty description.

The **reviews collection** for the reviews tool is built by `notebooks/week4/02-MultipleTools.ipynb` from the
reviews of the same 1,000 products (`data/Electronics_2022_2023_with_mainCategory_rating_100_sample_1000.jsonl`):
it drops one-word reviews and duplicates, keeps the 50 most helpful reviews per product (about 31k), embeds
them with Gemini and bulk-uploads them with indexing paused. Without this collection the agent still works; the
reviews tool replies that reviews are not available.

## API reference

| Method | Path | Description |
|---|---|---|
| `POST` | `/agent/chat` | Ask the agent. Send `thread_id` to continue a conversation. |
| `POST` | `/submit_feedback` | Rate an agent answer (thumbs up/down and/or a comment) by its `trace_id`. |
| `POST` | `/rag/chat` | Single-shot RAG: one search, one answer. |
| `POST` | `/chat` | Plain LLM chat over OpenAI, Groq or Gemini. |
| `GET` | `/models` | Available providers and models. |
| `GET` | `/health` | Liveness check. |

**Start a conversation**, then continue it with the returned `thread_id`:

```bash
curl -s -X POST localhost:8000/agent/chat -H 'content-type: application/json' \
  -d '{"question": "Can I get some earphones for running?"}'
```

```json
{
  "request_id": "694a1a4d0ff44c13...",
  "thread_id": "902d801a...",
  "answer": "Here are the top earphones for running available in stock: ...",
  "references": [
    { "id": "B0BN48FNT5", "description": "AOTONOK Wireless Earbud ...", "rating": 4.2, "price": 25.99, "image": "https://..." }
  ],
  "question_relevant": true,
  "iterations": 2,
  "trace_id": "01a2a1b2-7ba0-70c0-ab3a-1b36d46b91cb"
}
```

```bash
curl -s -X POST localhost:8000/agent/chat -H 'content-type: application/json' \
  -d '{"question": "Which of them is the cheapest?", "thread_id": "902d801a..."}'
```

| Field | Meaning |
|---|---|
| `thread_id` | Conversation ID. Omit it to start a new conversation. |
| `references` | Products the answer used: only products a search actually returned, with catalog rating, price and image. |
| `question_relevant` | `false` when no part of the question was about products; the answer is then a clarification. |
| `iterations` | Number of agent LLM calls in this turn. |
| `trace_id` | LangSmith trace of this answer, for `/submit_feedback`. `null` when tracing is off. |
| `request_id` | Unique per request; also in the server logs and the LangSmith trace. |

**Rate an answer** with its `trace_id`. Send a score, a comment, or both:

```bash
curl -s -X POST localhost:8000/submit_feedback -H 'content-type: application/json' \
  -d '{"trace_id": "01a2a1b2-...", "feedback_score": 0, "feedback_text": "Prices were wrong", "thread_id": "902d801a..."}'
```

`feedback_score` is `1` (helpful) or `0` (not helpful). The response is `{"request_id": "...", "status": "recorded"}`.

**`/rag/chat`** takes `{"question": "...", "top_k": 5}` (`top_k` 1–20) and returns `request_id`, `answer` and
`references`.

| Status | Meaning |
|---|---|
| `400` | Missing API key (e.g. `GEMINI_API_KEY`) |
| `422` | Invalid request (empty question, malformed `thread_id`, `top_k` out of range) |
| `502` | Upstream provider failure (Gemini, Cohere, Qdrant) |
| `503` | Conversation database (Postgres) unavailable (`/agent/chat`), or LangSmith not configured (`/submit_feedback`) |

## Configuration

Settings are read from the environment or `.env` (`apps/api/src/api/core/config.py`).

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | | **Required.** Embeddings and generation |
| `COHERE_API_KEY` | | Reranking (skipped without it) |
| `LANGSMITH_API_KEY`, `LANGSMITH_TRACING`, `LANGSMITH_PROJECT` | | Tracing |
| `OPENAI_API_KEY`, `GROQ_API_KEY` | | `/chat` providers; OpenAI is also the eval judge |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant (Compose sets `http://qdrant:6333`) |
| `QDRANT_COLLECTION` | `Amazon-items-collection-01-hybrid-search` | Product collection |
| `QDRANT_REVIEWS_COLLECTION` | `Amazon-items-collection-01-reviews` | Review collection (reviews tool) |
| `POSTGRES_PASSWORD` | | **Required for the agent.** Password of the Compose Postgres, kept out of the URL |
| `POSTGRES_URI` | `postgresql://langgraph_user@localhost:5433/langgraph_db` | Conversation store (Compose sets the in-network URL) |
| `GENERATION_MODEL` | `gemini-3.5-flash` | LLM for router, agent and RAG |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Dense embeddings (also the vector name) |
| `PREFETCH_K` / `RERANK_CANDIDATES` | `20` / `20` | Candidates per search / sent to the reranker |
| `RERANK_MODEL` | `rerank-v4.0-pro` | Cohere model |
| `API_URL` (UI) | `http://localhost:8000` | Where the UI calls the API |

To add a model to the `/chat` endpoint, edit `MODELS` in `apps/api/src/api/llm.py`.

## Observability and evaluation

**Tracing.** Every request is one LangSmith trace:

- **`agent_pipeline`:** one step per graph node, with the router and agent LLM calls (token usage and prompt
  version) and each tool call's embedding, retrieval and rerank steps.
- **`rag_pipeline`:** one step per stage.

Traces carry the `request_id` and, for the agent, the `thread_id`, so a conversation's turns are grouped together.

```bash
# .env
LANGSMITH_API_KEY=...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=ai-eng
```

**User feedback.** Each agent turn is one trace. The intent router, the first node of every turn, records the
trace ID, and `/agent/chat` returns it. The UI shows thumbs up/down and a comment box under each answer, and
`/submit_feedback` saves them on that trace as two feedback records:

| Key | Content |
|---|---|
| `thumbs` | score `1` (helpful) or `0` (not helpful) |
| `comment` | the user's text |

Each record has one fixed ID per answer, derived from the trace ID. A changed vote or a new comment updates the
record instead of adding another, so each answer's vote counts once. The feedback also stores the `thread_id`
and `request_id`. In LangSmith you can then filter traces by `thumbs = 0` and open the failing turns with their
full context: router decision, tool calls, retrieved products. Without LangSmith, answers have no trace ID: the
UI hides the buttons and `/submit_feedback` returns 503.

**Evaluation.** `apps/api/evals/evals_retriever.py` runs the RAG pipeline over the LangSmith dataset
`rag_evaluation_dataset` and scores it with [ragas](https://docs.ragas.io), using `gpt-4.1-mini` as the judge:

| Metric | Question it answers |
|---|---|
| Faithfulness | Is the answer supported by the retrieved products? |
| Response relevancy | Does the answer address the question? |
| Context precision (ID-based) | What share of the retrieved products are expected ones? |
| Context recall (ID-based) | What share of the expected products were retrieved? |

```bash
make eval                                             # full dataset, uploaded as a LangSmith experiment
make eval-quick                                       # first 10 examples, nothing uploaded
make eval ARGS="--top-k 10 --experiment-prefix rag-top10"
```

Experiments record the model, retrieval settings and prompt version, so runs can be compared.

## Testing

```bash
make test        # 48 tests, ~5 s; no API keys, Qdrant, Postgres or LangSmith needed
```

The tests in `apps/api/tests/` cover:

- **Agent helpers:** tool-argument parsing and validation, tool descriptions, Gemini message mapping, and
  reference grounding (invented IDs dropped).
- **Graph logic, with the LLM stubbed:** the conversation-history window, the per-turn reset, routing, final-answer
  handling and the iteration cap.
- **Reviews tool:** argument cleanup and limits, one line per review (a review can't inject a product line),
  a missing collection, and product references from review results.
- **Conversation store:** a missing `POSTGRES_PASSWORD` fails fast, and the password is never put in the URL or
  in the error returned to the client.
- **User feedback:** the router records the turn's trace ID; thumbs down (score 0) is saved; a changed vote or
  new comment updates the same record; feedback is refused without LangSmith.
- **HTTP layer:** `thread_id` and `trace_id` round-trips, input validation and error status codes.

## Project structure

```
apps/
├── api/                              FastAPI backend (uv workspace member)
│   ├── src/api/
│   │   ├── app.py                    app setup, /health, /models, /chat
│   │   ├── agents/
│   │   │   ├── graph.py              LangGraph agent: intent router + ReAct loop, multi-turn
│   │   │   ├── checkpointer.py       Postgres checkpointer (connection pool, created on first use)
│   │   │   ├── tools.py              agent tools: product search, review search
│   │   │   ├── rag.py                embeddings, hybrid retrieval, rerank, RAG pipeline
│   │   │   ├── prompts/              versioned prompts: rag, intent_router, agent (YAML + Jinja)
│   │   │   └── utils/                prompt loading, tool descriptions, Gemini helpers
│   │   ├── api/                      routers (/agent, /rag, /submit_feedback), request/response models, middleware
│   │   │   └── processors/           submit_feedback: user feedback on LangSmith traces
│   │   ├── core/config.py            settings from env / .env
│   │   ├── ingest.py                 load products into Qdrant
│   │   └── llm.py                    provider calls for /chat
│   ├── evals/evals_retriever.py      ragas evaluation on LangSmith
│   ├── tests/                        pytest suite
│   └── Dockerfile
└── ui/                               Streamlit app (+ Dockerfile)
notebooks/                            step-by-step development, see below
docs/images/                          README screenshots
docker-compose.yml · Makefile · pyproject.toml (uv workspace) · uv.lock
```

`data/`, `qdrant_storage/` and `postgres_data/` are created locally and git-ignored.

## Notebooks

The app was built step by step in notebooks; each stage was then ported to `apps/api`.
Notebooks are committed without outputs (run them to see results). An [nbstripout](https://github.com/kynan/nbstripout)
git filter clears outputs on commit while keeping them in your local copy; enable it once per clone with
`uv run nbstripout --install --attributes .gitattributes`.

| Stage | Notebook | Topic |
|---|---|---|
| Basics | `pre/01-llm-apis` | OpenAI, Groq and Gemini APIs |
| Week 1: RAG | `01-explore-amazon-dataset` | Explore and sample the Electronics data |
| | `02-RAG_Preprocessing_Amazon` | Embed products (Gemini) and load them into Qdrant |
| | `03-RAG_pipeline` | Retrieve, build the prompt, generate |
| | `04-RAG_Evaluation`, `05-RAG_Evals` | Evaluation dataset and ragas metrics |
| Week 2: retrieval | `01/02-Structured-Outputs` | instructor + pydantic answers with references |
| | `03-Hybrid-Search` | Dense + BM25 collection with RRF |
| | `04-Reranking` | Cohere reranking |
| | `05-Prompt-Versioning` | Prompts as Jinja templates in YAML |
| Week 3: agents | `01-Langraph` | LangGraph state, ToolNode, ReAct loop |
| | `02-Query-Rewriting` | Query expansion, parallel retrieval with `Send` |
| | `03-Router` | Intent router in front of the RAG graph |
| | `04-Agent-SingleTurn` | Intent router + ReAct agent |
| Week 4: memory, tools, feedback | `01-MultiTurn-Agent` | Multi-turn agent with a Postgres checkpointer |
| | `02-MultipleTools` | Reviews collection and the reviews search tool |
| | `03-Human-Feedback` | Attach feedback (score, comment) to a LangSmith trace |

## Make targets

| Target | Description |
|---|---|
| `make up` / `make run` | Build and start the whole stack (detached / attached) |
| `make down` / `make restart` | Stop / restart the stack |
| `make logs`, `make logs-api`, `make logs-ui` | Follow logs |
| `make qdrant`, `make postgres` | Start only Qdrant / Postgres (`-down` variants stop them) |
| `make test` | Unit tests |
| `make eval`, `make eval-quick` | RAG evaluation (full / 10 examples, no upload) |
| `make shell-api`, `make shell-ui` | Shell in a container |
| `make clean` | Remove containers and local images |

## Limitations and next steps

- **Conversation restore:** a browser refresh starts a new UI session. The conversation is still saved in
  Postgres, but the UI has no history endpoint to reload it yet.
- **Streaming:** answers arrive in one response (about 10–30 s for agent turns); streaming would improve
  perceived latency.
- **Agent evaluation:** the ragas suite scores the RAG pipeline; agent-level evals (routing accuracy, tool use,
  multi-turn follow-ups) are a natural next step. Thumbs-down answers are a ready source of test cases: they can
  be added from LangSmith to an evaluation dataset.
- **Anonymous feedback:** there are no user accounts, so anyone who has an answer's `trace_id` can rate it.
  Trace IDs are hard-to-guess UUIDs, and only the client that asked the question receives one.
- **Catalog size:** the demo collection holds 1,000 products; ingestion is batch-based and idempotent, but a
  larger catalog would call for async embedding and payload indexes on filter fields.

---

<div align="center">
<sub>Data: <a href="https://amazon-reviews-2023.github.io/">Amazon Reviews 2023</a> (Hou et al., 2024).</sub>
</div>
