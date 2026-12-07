"""ONNX Runtime classifier wrapper."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


class ONNXClassifier:
    """Load the ONNX model once and reuse it for every prediction."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        labels_path: str | Path | None = None,
        num_threads: int = 2,
    ) -> None:
        model_path = Path(model_path or MODEL_DIR / "model.onnx")
        labels_path = Path(labels_path or MODEL_DIR / "class_labels.json")

        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        if not labels_path.exists():
            raise FileNotFoundError(
                f"Class labels not found: {labels_path}"
            )

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = num_threads

        providers = ["CPUExecutionProvider"]
        if os.environ.get("ORT_DEVICE") == "gpu":
            ort.preload_dlls()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=providers,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.class_labels: list[str] = json.loads(
            labels_path.read_text(encoding="utf-8")
        )

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Resize to 224x224, scale to [0, 1], NCHW, batch dimension."""
        image = image.convert("RGB").resize((224, 224))
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = np.transpose(array, (2, 0, 1))  # HWC -> CHW
        return np.expand_dims(array, axis=0)  # add batch dimension

    def predict(self, image: Image.Image) -> str:
        """Return the predicted class label."""
        inputs = {self.input_name: self.preprocess(image)}
        outputs = self.session.run(None, inputs)
        logits = outputs[0][0]
        index = int(np.argmax(logits))
        return self.class_labels[index]

    def get_execution_provider(self) -> str:
        """Return the provider actually in use (for /health)."""
        return self.session.get_providers()[0]