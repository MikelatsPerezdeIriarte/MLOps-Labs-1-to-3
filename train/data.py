"""Dataset and DataLoader helpers for Oxford-IIIT Pet."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet


def get_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Return train and validation transforms.

    The model contains its own normalization layer, so the transforms
    only resize and convert to tensor (values in [0, 1]).
    """
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ]
    )
    return train_tf, val_tf


def get_datasets(
    data_dir: str | Path = "data",
    image_size: int = 224,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[Subset, Subset, Dataset, list[str]]:
    """Create train/val splits from trainval and return the test set."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    train_tf, val_tf = get_transforms(image_size)

    trainval_full = OxfordIIITPet(
        root=str(data_dir),
        split="trainval",
        target_types="category",
        download=True,
        transform=train_tf, 
    )

    test_full = OxfordIIITPet(
        root=str(data_dir),
        split="test",
        target_types="category",
        download=True,
        transform=val_tf,
    )

    n_total = len(trainval_full)
    n_val = int(n_total * val_fraction)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n_total, generator=generator).tolist()
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]

    train_base = OxfordIIITPet(
        root=str(data_dir),
        split="trainval",
        target_types="category",
        download=True,
        transform=train_tf,
    )
    val_base = OxfordIIITPet(
        root=str(data_dir),
        split="trainval",
        target_types="category",
        download=True,
        transform=val_tf,
    )

    train_subset = Subset(train_base, train_idx)
    val_subset = Subset(val_base, val_idx)

    class_names = trainval_full.classes 

    return train_subset, val_subset, test_full, class_names


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 2,
) -> DataLoader:
    """Create a DataLoader."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )