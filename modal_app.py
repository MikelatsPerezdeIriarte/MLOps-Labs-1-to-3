"""Deploy the FastAPI backend on Modal using the Docker Hub image."""

import os

import modal

app = modal.App("mlops-lab2-backend")

# Pull the image pushed by the CI/CD pipeline
image = modal.Image.from_registry(
    f"docker.io/{os.environ['DOCKERHUB_USERNAME']}/mlops-labs:latest",
    add_python="3.13",
)


@app.function(image=image)
@modal.asgi_app()
def serve():
    """Serve the FastAPI app."""
    from api.api import app as fastapi_app

    return fastapi_app