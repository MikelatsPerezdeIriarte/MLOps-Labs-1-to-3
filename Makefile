.PHONY: install lint format format-check test all run-api clean

install:
	uv sync --locked

lint:
	uv run pylint mylib cli api tests

format:
	uv run black mylib cli api tests

format-check:
	uv run black --check mylib cli api tests

test:
	uv run pytest --cov=mylib --cov=cli --cov=api --cov-report=term-missing

all: install format-check lint test

run-api:
	uv run uvicorn api.api:app --reload --host 0.0.0.0 --port 8000

clean:
	rm -rf .pytest_cache .coverage htmlcov
	find . -type d -name "__pycache__" -exec rm -rf {} +