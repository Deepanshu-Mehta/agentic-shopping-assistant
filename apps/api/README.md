# api

FastAPI backend of the Product Assistant: the multi-turn LangGraph agent (`/agent/chat`), the RAG pipeline
(`/rag/chat`) and a generic multi-provider LLM endpoint (`/chat`).

```bash
uv run --package api uvicorn api.app:app --reload --app-dir apps/api/src   # run
uv run --package api pytest apps/api/tests -q                              # test
```

See the [root README](../../README.md) for architecture, setup and API reference.
