"""Training loop with MLflow logging."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import torch
from mlflow.models import infer_signature
from torch import nn
from torch.utils.data import DataLoader

from train.model import build_model


def set_seed(seed: int) -> None:
    """Fix all relevant seeds."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_names: list[str],
    config: dict,
    register_model: bool = False,
    registered_model_name: str | None = None,
) -> tuple[nn.Module, float, float]:
    """Train a model and log the run to MLflow.

    Returns the trained model and the final validation accuracy.
    """
    set_seed(config["seed"])
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = build_model(
        config["architecture"],
        num_classes=len(class_names),
        freeze_backbone=config.get("freeze_backbone", True),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config["learning_rate"],
    )

    best_val_acc = 0.0

    for epoch in range(config["epochs"]):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        train_loss /= train_total
        train_acc = train_correct / train_total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss /= val_total
        val_acc = val_correct / val_total
        best_val_acc = max(best_val_acc, val_acc)

        mlflow.log_metrics(
            {
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            },
            step=epoch,
        )
 
    labels_path = Path("class_labels.json")
    labels_path.write_text(json.dumps(class_names), encoding="utf-8")
    mlflow.log_artifact(str(labels_path), artifact_path="labels")
    labels_path.unlink()

    if register_model and registered_model_name:
        model.eval()
        sample_input = torch.randn(1, 3, 224, 224).to(device)

        with torch.no_grad():
            sample_output = model(sample_input)

        input_np = sample_input.cpu().numpy()
        output_np = sample_output.cpu().numpy()

        signature = infer_signature(input_np, output_np)

        mlflow.pytorch.log_model(
            model,
            artifact_path="model",
            registered_model_name=registered_model_name,
            serialization_format="pickle",
            input_example=sample_input,
            signature=signature
        )

    return model, best_val_acc