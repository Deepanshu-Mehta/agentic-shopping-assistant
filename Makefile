.PHONY: build up run down restart logs logs-api logs-ui shell-api shell-ui clean lock

build:
	docker compose build

up:
	docker compose up -d --build
	@echo "UI:  http://localhost:8501"
	@echo "API: http://localhost:8000/docs"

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
