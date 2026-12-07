"""FastAPI application for Lab 3."""

from __future__ import annotations

import io
import json
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from PIL import Image
from starlette.concurrency import run_in_threadpool

from mylib.classifier import ONNXClassifier
from mylib.image_ops import resize_image, to_grayscale

BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ONNX classifier once at startup."""
    app.state.classifier = ONNXClassifier(num_threads=2)
    yield


app = FastAPI(
    title="MLOps Lab3 API",
    description="Pet breed classifier using ONNX Runtime.",
    version="0.3.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    """Render the API home page."""
    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={"title": "MLOps Lab3 API"},
    )


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    """Health check including the model version and execution provider."""
    classifier: ONNXClassifier = request.app.state.classifier
    metadata_path = BASE_DIR / "model" / "model_metadata.json"
    metadata = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    return {
        "status": "ok",
        "device": classifier.get_execution_provider(),
        "model_version": str(metadata.get("version", "unknown")),
    }


async def _read_image(file: UploadFile) -> Image.Image:
    """Validate and read an uploaded image."""
    if file.content_type is None or not file.content_type.startswith(
        "image/"
    ):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
        return image.convert("RGB")
    except OSError as exc:
        raise HTTPException(
            status_code=400, detail="Invalid image file"
        ) from exc

def _image_response(image: Image.Image) -> Response:
    """Return a PIL image as a PNG HTTP response."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return Response(content=buffer.getvalue(), media_type="image/png")

@app.post("/predict")
async def predict_endpoint(
    request: Request, file: UploadFile = File(...)
) -> dict[str, str]:
    """Predict the breed of an uploaded image."""
    image = await _read_image(file)
    classifier: ONNXClassifier = request.app.state.classifier
    predicted = await run_in_threadpool(classifier.predict, image)
    return {
        "filename": file.filename or "",
        "predicted_class": predicted,
    }

@app.post("/resize")
async def resize_endpoint(
    file: UploadFile = File(...),
    width: int = Form(...),
    height: int = Form(...),
) -> Response:
    """Resize an uploaded image."""
    image = await _read_image(file)
    try:
        resized = resize_image(image, width, height)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    
    # Convert to PNG for the response
    buffer = io.BytesIO()
    resized.save(buffer, format="PNG")
    buffer.seek(0)
    return Response(content=buffer.getvalue(), media_type="image/png")


@app.post("/preprocess")
async def preprocess_endpoint(file: UploadFile = File(...)) -> Response:
    """Convert an uploaded image to grayscale."""
    image = await _read_image(file)
    gray = to_grayscale(image)
    
    buffer = io.BytesIO()
    gray.save(buffer, format="PNG")
    buffer.seek(0)
    return Response(content=buffer.getvalue(), media_type="image/png")


if __name__ == "__main__":
    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)
