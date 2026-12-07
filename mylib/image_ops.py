"""Image operations used by the CLI and API."""

from __future__ import annotations

import random

from PIL import Image, ImageOps

CLASS_NAMES = ["cat", "dog", "bird", "car", "tree", "person"]


def predict_class(image: Image.Image) -> str:
    """Return a random class name for the given image.

    In Lab 1 there is no real model yet, so the prediction is random.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL Image")
    return random.choice(CLASS_NAMES)


def resize_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize an image to the given width and height."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL Image")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive integers")
    return image.resize((width, height), Image.Resampling.LANCZOS)


def to_grayscale(image: Image.Image) -> Image.Image:
    """Preprocess an image by converting it to grayscale."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL Image")
    return ImageOps.autocontrast(image.convert("L"))
