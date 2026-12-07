"""Tests for the FastAPI API."""

import io

from fastapi.testclient import TestClient
from PIL import Image

from api.api import app
from mylib.image_ops import CLASS_NAMES

client = TestClient(app)


def _image_bytes() -> io.BytesIO:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 10), "blue").save(buffer, format="JPEG")
    buffer.seek(0)
    return buffer


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_home() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "MLOps Lab1 API" in response.text


def test_predict_endpoint() -> None:
    response = client.post(
        "/predict",
        files={"file": ("test.jpg", _image_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    assert response.json()["predicted_class"] in CLASS_NAMES


def test_predict_rejects_non_image() -> None:
    response = client.post(
        "/predict",
        files={"file": ("bad.txt", io.BytesIO(b"not an image"), "text/plain")},
    )
    assert response.status_code == 400


def test_resize_endpoint() -> None:
    response = client.post(
        "/resize",
        files={"file": ("test.jpg", _image_bytes(), "image/jpeg")},
        data={"width": "50", "height": "40"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"

    with Image.open(io.BytesIO(response.content)) as image:
        assert image.size == (50, 40)


def test_resize_rejects_invalid_dimensions() -> None:
    response = client.post(
        "/resize",
        files={"file": ("test.jpg", _image_bytes(), "image/jpeg")},
        data={"width": "0", "height": "40"},
    )
    assert response.status_code == 400


def test_preprocess_endpoint() -> None:
    response = client.post(
        "/preprocess",
        files={"file": ("test.jpg", _image_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200

    with Image.open(io.BytesIO(response.content)) as image:
        assert image.mode == "L"
