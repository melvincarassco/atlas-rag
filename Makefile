.PHONY: sync dev dev-api dev-web test lint typecheck eval up down

sync:
	uv sync

dev-api:
	ATLAS_QDRANT_IN_MEMORY=true uv run uvicorn backend.app.api.main:app --reload --port 8000

dev-web:
	cd frontend && npm run dev

test:
	uv run pytest -v --cov=backend/app --cov-report=term-missing

lint:
	uv run ruff check .

typecheck:
	uv run mypy backend eval

eval:
	uv run atlas-eval --dataset eval/dataset.jsonl --docs-dir data/sample_docs --min-recall 0.80 --min-mrr 0.65

up:
	docker compose up --build -d

down:
	docker compose down
