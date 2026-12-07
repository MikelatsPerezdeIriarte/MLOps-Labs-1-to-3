"""Tests for the Gradio GUI helper function."""

import tempfile
from unittest.mock import Mock, patch

import requests
from PIL import Image

from gui.app import classify_image


@patch("gui.app.requests.post")
def test_classify_image_success(mock_post: Mock) -> None:
    mock_response = Mock()
    mock_response.json.return_value = {"predicted_class": "cat"}
    mock_response.raise_for_status.return_value = None
    mock_post.return_value = mock_response

    # Create a tiny temporary image file

    with tempfile.NamedTemporaryFile(suffix=".jpg") as tmp:
        Image.new("RGB", (10, 10), "white").save(tmp.name)
        result = classify_image(tmp.name)

    assert "cat" in result


def test_classify_image_none() -> None:
    assert classify_image(None) == "Please upload an image."


@patch("gui.app.requests.post")
def test_classify_image_api_error(mock_post: Mock) -> None:
    mock_post.side_effect = requests.exceptions.ConnectionError("Connection refused")

    with tempfile.NamedTemporaryFile(suffix=".jpg") as tmp:
        Image.new("RGB", (10, 10), "white").save(tmp.name)
        result = classify_image(tmp.name)

    assert "Error calling API" in result
