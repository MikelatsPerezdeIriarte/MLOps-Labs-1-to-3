"""Tests for the logic module."""

import pytest
from PIL import Image

from mylib.image_ops import (
    CLASS_NAMES,
    predict_class,
    resize_image,
    to_grayscale,
)


def test_predict_class_returns_known_class() -> None:
    image = Image.new("RGB", (10, 10), "white")
    assert predict_class(image) in CLASS_NAMES


def test_resize_image_returns_expected_size() -> None:
    image = Image.new("RGB", (100, 50), "red")
    resized = resize_image(image, 40, 20)
    assert resized.size == (40, 20)


def test_resize_image_rejects_invalid_size() -> None:
    image = Image.new("RGB", (100, 50), "red")
    with pytest.raises(ValueError):
        resize_image(image, 0, 20)


def test_to_grayscale_returns_l_mode() -> None:
    image = Image.new("RGB", (10, 10), "blue")
    gray = to_grayscale(image)
    assert gray.mode == "L"
