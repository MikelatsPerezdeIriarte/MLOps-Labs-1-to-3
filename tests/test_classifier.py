"""Tests for the ONNX classifier."""

from pathlib import Path

import pytest
from PIL import Image

from mylib.classifier import ONNXClassifier


@pytest.fixture(scope="module")
def classifier() -> ONNXClassifier:
    return ONNXClassifier()


def test_predict_returns_string(classifier: ONNXClassifier) -> None:
    image = Image.new("RGB", (300, 300), "white")
    result = classifier.predict(image)
    assert isinstance(result, str)
    assert len(result) > 0


def test_preprocess_shape(classifier: ONNXClassifier) -> None:
    image = Image.new("RGB", (100, 100), "black")
    array = classifier.preprocess(image)
    assert array.shape == (1, 3, 224, 224)
    assert array.min() >= 0.0
    assert array.max() <= 1.0
