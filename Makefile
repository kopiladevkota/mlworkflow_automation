.PHONY: install env test lint web site up benchmark

install: ## Engine, server, interface and test tools
	python -m pip install -e ".[dev]"

env: ## Create .env with random secrets (never overwrites one)
	@test ! -e .env || (echo ".env already exists" && exit 1)
	@python -c "import base64, os, secrets; print('SECRET_KEY=' + secrets.token_urlsafe(48)); print('ENCRYPTION_KEYS=' + base64.urlsafe_b64encode(os.urandom(32)).decode()); print('POSTGRES_PASSWORD=' + secrets.token_hex(24)); print('ENVIRONMENT=production'); print('# LLM_PROVIDER=groq'); print('# GROQ_API_KEY=')" > .env
	@echo "Created .env"

test: ## Everything, including the end-to-end tests (needs redis-server)
	python -m pytest

lint:
	ruff check src server tests benchmarks && ruff format --check src server tests

web: ## The website with live reload
	cd web && npm ci && npm run dev

site: ## Build the website into web/dist
	cd web && npm ci && npm run build

up: ## The server edition, with Docker
	docker compose up --build

benchmark:
	python benchmarks/run.py --seeds 3 && python benchmarks/summarise.py
