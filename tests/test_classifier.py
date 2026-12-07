"""Tests for the ONNX classifier."""

import pytest
from PIL import Image

from mylib.classifier import ONNXClassifier


@pytest.fixture(scope="module")
def onnx_classifier() -> ONNXClassifier:  # Renamed fixture
    return ONNXClassifier()


def test_predict_returns_string(
    onnx_classifier: ONNXClassifier,
) -> None:  # Use new name
    image = Image.new("RGB", (300, 300), "white")
    result = onnx_classifier.predict(image)
    assert isinstance(result, str)
    assert len(result) > 0


def test_preprocess_shape(onnx_classifier: ONNXClassifier) -> None:  # Use new name
    image = Image.new("RGB", (100, 100), "black")
    array = onnx_classifier.preprocess(image)
    assert array.shape == (1, 3, 224, 224)
    assert array.min() >= 0.0
    assert array.max() <= 1.0
