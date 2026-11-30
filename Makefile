.PHONY: test eval eval-quick qdrant qdrant-down logs-qdrant postgres postgres-down build up run down restart logs logs-api logs-ui shell-api shell-ui clean lock

build:
	docker compose build

up:
	docker compose up -d --build
	@echo "UI:  http://localhost:8501"
	@echo "API: http://localhost:8000/docs"

qdrant:
	docker compose up -d qdrant
	@echo "Qdrant dashboard: http://localhost:6333/dashboard"

qdrant-down:
	docker compose stop qdrant

logs-qdrant:
	docker compose logs -f qdrant

# Postgres for the agent's conversations (LangGraph checkpoints), localhost:5433
postgres:
	docker compose up -d postgres

postgres-down:
	docker compose stop postgres

# Unit tests (no API keys or services needed)
test:
	uv run --package api pytest apps/api/tests -q

# Evaluate the RAG pipeline on the LangSmith dataset (needs keys in .env).
# Extra options:  make eval ARGS="--top-k 10 --experiment-prefix rag-top10"
eval: qdrant
	uv run --package api python apps/api/evals/evals_retriever.py $(ARGS)

# Quick local check on 10 examples; nothing is uploaded to LangSmith
eval-quick: qdrant
	uv run --package api python apps/api/evals/evals_retriever.py --limit 10 --no-upload $(ARGS)

run:
	docker compose up --build

down:
	docker compose down

restart: down up

logs:
	docker compose logs -f

logs-api:
	docker compose logs -f api

logs-ui:
	docker compose logs -f ui

shell-api:
	docker compose exec api bash

shell-ui:
	docker compose exec ui bash

lock:
	uv lock

clean:
	docker compose down --rmi local -v
