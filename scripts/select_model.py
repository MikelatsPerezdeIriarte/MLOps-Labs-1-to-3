"""Select the best registered model and export it to ONNX."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import onnxruntime as ort
import torch
from mlflow import MlflowClient
from mlflow.artifacts import download_artifacts

from train.data import get_datasets, make_loader

MODEL_NAME = "workspace.default.lab3_pet_classifier"
OUTPUT_DIR = Path("model")


def select_and_export() -> None:
    """Query versions, pick the best by val accuracy, export to ONNX."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    client = MlflowClient()

    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise RuntimeError(f"No versions found for model {MODEL_NAME}")

    best_version = None
    best_val_acc = -1.0

    for v in versions:
        run = client.get_run(v.run_id)
        val_acc = run.data.metrics.get("best_val_accuracy", -1.0)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_version = v

    if best_version is None:
        raise RuntimeError("Could not determine best version")

    print(
        f"Best version: {best_version.version}, "
        f"val accuracy: {best_val_acc:.4f}, "
        f"run_id: {best_version.run_id}"
    )

    model_uri = f"models:/{MODEL_NAME}/{best_version.version}"
    model = mlflow.pytorch.load_model(model_uri)
    model.to("cpu")
    model.eval()

    _, _, test_ds, _class_names = get_datasets()
    test_loader = make_loader(test_ds, batch_size=64, shuffle=False)

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    test_acc = correct / total
    client.log_metric(best_version.run_id, "test_accuracy", test_acc)
    print(f"Test accuracy: {test_acc:.4f}")

    onnx_path = OUTPUT_DIR / "model.onnx"
    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        opset_version=18,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        external_data=False,
    )

    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    torch_out = model(dummy_input).detach().numpy()
    onnx_out = session.run(None, {input_name: dummy_input.numpy()})[0]
    np.testing.assert_allclose(torch_out, onnx_out, rtol=1e-4, atol=1e-4)
    print("ONNX export verified against PyTorch output.")

    labels_artifact = download_artifacts(
        run_id=best_version.run_id, artifact_path="labels/class_labels.json"
    )
    labels = json.loads(Path(labels_artifact).read_text(encoding="utf-8"))
    (OUTPUT_DIR / "class_labels.json").write_text(
        json.dumps(labels), encoding="utf-8"
    )

    client.set_registered_model_alias(
        MODEL_NAME, "champion", best_version.version
    )

    metadata = {
        "registered_model": MODEL_NAME,
        "version": best_version.version,
        "run_id": best_version.run_id,
        "val_accuracy": best_val_acc,
        "test_accuracy": test_acc,
        "onnx_size_bytes": onnx_path.stat().st_size,
    }
    (OUTPUT_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("Model artifacts saved to model/")


if __name__ == "__main__":
    select_and_export()