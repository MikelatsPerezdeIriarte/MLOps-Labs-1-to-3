"""Deploy the Gradio GUI on Modal."""

import os

import modal

app = modal.App("mlops-lab2-gui")

# Build a small image with the GUI requirements and source
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install_from_requirements("gui/requirements.txt")
    .add_local_dir("gui", remote_path="/root/gui")
)

API_URL = os.environ.get("BACKEND_API_URL", "http://localhost:8000")


@app.function(
    image=image,
    env={"API_URL": API_URL},
    max_containers=1,  # Gradio keeps sessions in memory
)
@modal.asgi_app()
def ui():
    """Serve the Gradio app."""
    from gui.app import demo

    return demo