# MLOps Lab 1

![CI](https://github.com/MikelatsPerezdeIriarte/MLOps-Lab1/actions/workflows/ci.yml/badge.svg)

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