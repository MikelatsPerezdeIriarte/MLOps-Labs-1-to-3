# MLOps Lab 1

![CI/CD](https://github.com/MikelatsPerezdeIriarte/MLOps-Labs-1-to-3/actions/workflows/cicd.yml/badge.svg)

Project for MLOps Lab 1.

## Features

- Image class prediction with a random class.
- Image resizing.
- Image preprocessing to grayscale.
- Click CLI.
- FastAPI API with `/health`, `/predict`, `/resize` and `/preprocess`.
- Tests with pytest.
- CI with GitHub Actions.

## Commands

```bash
make install
make format-check
make lint
make test
make all
make run-api

# MLOps Lab 2

## New in Lab 2

- Multi-stage Dockerfile for the FastAPI backend.
- Gradio GUI calling the backend `/predict` endpoint.
- CI/CD pipeline: build → Docker build/smoke-test/push → deploy backend → deploy GUI.
- Hosted on **Modal**.

## Local usage

```bash
make all            # format-check, lint, test
make run-api        # start FastAPI on :8000
make run-gui        # start Gradio on :7860 (needs the API running)
make docker-build   # build the Docker image
make docker-run     # run the container on :8000