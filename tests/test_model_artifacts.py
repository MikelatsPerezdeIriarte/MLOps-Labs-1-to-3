"""Check that the committed model artifacts exist."""

from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


def test_onnx_exists() -> None:
    assert (MODEL_DIR / "model.onnx").exists()


def test_labels_exist() -> None:
    assert (MODEL_DIR / "class_labels.json").exists()


def test_metadata_exists() -> None:
    assert (MODEL_DIR / "model_metadata.json").exists()
