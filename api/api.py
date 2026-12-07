"""FastAPI application for Lab 1."""

from __future__ import annotations

import io
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from PIL import Image

from mylib.image_ops import predict_class, resize_image, to_grayscale

BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app = FastAPI(
    title="MLOps Lab1 API",
    description="API to predict image classes, resize images and preprocess images.",
    version="0.1.0",
)


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    """Render the API home page."""
    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={"title": "MLOps Lab1 API"},
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


async def _read_image(file: UploadFile) -> Image.Image:
    """Read and validate an uploaded image."""
    if file.content_type is None or not file.content_type.startswith("image/"):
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
            status_code=400,
            detail="Invalid image file",
        ) from exc


def _image_response(image: Image.Image) -> Response:
    """Return a PIL image as a PNG HTTP response."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return Response(content=buffer.getvalue(), media_type="image/png")


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)) -> dict[str, str]:
    """Predict the class of an uploaded image."""
    image = await _read_image(file)
    return {
        "filename": file.filename or "",
        "predicted_class": predict_class(image),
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
    return _image_response(resized)


@app.post("/preprocess")
async def preprocess_endpoint(file: UploadFile = File(...)) -> Response:
    """Convert an uploaded image to grayscale."""
    image = await _read_image(file)
    return _image_response(to_grayscale(image))


if __name__ == "__main__":
    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)
