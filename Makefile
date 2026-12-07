.PHONY: install lint format format-check test all run-api clean docker-build docker-run run-gui train search select-model test-classifier

install:
	uv sync --locked

lint:
	uv run pylint --rcfile=.pylintrc mylib cli api tests

format:
	uv run black mylib cli api tests

format-check:
	uv run black --check mylib cli api tests

test:
	uv run pytest --cov=mylib --cov=cli --cov=api --cov=gui --cov-report=term-missing

all: install format-check lint test

run-api:
	uv run uvicorn api.api:app --reload --host 0.0.0.0 --port 8000

clean:
	rm -rf .pytest_cache .coverage htmlcov
	find . -type d -name "__pycache__" -exec rm -rf {} +

docker-build:
	docker build -t mlops-labs:local .

docker-run:
	docker run --rm -p 8000:8000 mlops-labs:local

run-gui:
	API_URL=http://localhost:8000 uv run python gui/app.py

train:
	uv run --env-file .env python -m train.search

select-model:
	uv run --env-file .env python -m scripts.select_model

test-classifier:
	uv run pytest tests/test_classifier.py tests/test_model_artifacts.py -v