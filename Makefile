.PHONY: help install install-dev test test-all lint api worker frontend up down \
        index seed eval eval-quick eval-set clean

# Use the project venv when present, otherwise whatever python is active — so
# this works with an external venv too. Override explicitly if you prefer:
#   make test PY=~/Developer/venv/bin/python
PY ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)
PIP ?= $(shell [ -x .venv/bin/pip ] && echo .venv/bin/pip || echo pip3)
SESSION ?= default
TOPIC ?= retrieval augmented generation
COUNT ?= 50
UNANSWERABLE ?= 15

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

.venv:
	python3 -m venv .venv

install: .venv ## Install runtime dependencies
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -r requirements.txt

install-dev: .venv ## Install runtime + dev dependencies
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -r requirements-dev.txt

test: ## Run the fast test suite
	$(PY) -m pytest -q -m "not slow"

test-all: ## Run every test, including ones needing model downloads
	$(PY) -m pytest -q

api: ## Run the FastAPI server
	$(PY) -m uvicorn backend.main:app --reload --port 8000

worker: ## Run the Celery worker
	$(PY) -m celery -A backend.celery_app worker --loglevel=info --pool=solo

frontend: ## Run the Vite dev server
	cd frontend && npm run dev

up: ## Start the full stack in Docker
	docker compose up --build

down: ## Stop the Docker stack
	docker compose down

index: ## Index papers for a topic:  make index TOPIC="..." SESSION=default
	$(PY) fetch_and_index.py "$(TOPIC)"

seed: ## Index the pinned benchmark corpus (reproducible; use this before eval)
	$(PY) -m evaluation.seed_corpus --session $(SESSION)

eval-set: ## Generate an eval set from an indexed session
	$(PY) -m evaluation.generate_eval_set --session $(SESSION) --count $(COUNT) --unanswerable $(UNANSWERABLE)

eval: ## Full eval with the reranker ablation
	$(PY) -m evaluation.run_eval --session $(SESSION) --arms cross-encoder,none

eval-quick: ## Fast eval sanity check (10 questions, reranked arm only)
	$(PY) -m evaluation.run_eval --session $(SESSION) --arms cross-encoder --limit 10

clean: ## Remove caches and build artefacts
	rm -rf .pytest_cache **/__pycache__ frontend/dist evaluation/.cache
