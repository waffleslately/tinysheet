"""Fashion-MNIST loading with deterministic 55k train / 5k val split."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def _make_split_indices(total: int, val_size: int, seed: int) -> Tuple[list[int], list[int]]:
    if val_size <= 0 or val_size >= total:
        raise ValueError(f"val_size must be in (0, {total}), got {val_size}")
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total, generator=gen).tolist()
    val_idx = sorted(perm[:val_size])
    train_idx = sorted(perm[val_size:])
    return train_idx, val_idx


def _raw_to_tensors(ds: datasets.FashionMNIST) -> Tuple[torch.Tensor, torch.Tensor]:
    # Store uint8 pixels (N, 1, 28, 28) -> float [0, 1] for model input.
    images = ds.data.unsqueeze(1).float().div(255.0)
    targets = ds.targets.long()
    return images, targets


def _raw_to_uint8(ds: datasets.FashionMNIST) -> Tuple[np.ndarray, np.ndarray]:
    images = ds.data.numpy().astype(np.uint8)  # (N, 28, 28)
    targets = ds.targets.numpy().astype(np.int64)
    return images, targets


def get_train_val_datasets(
    root: str | Path = "data",
    val_size: int = 5000,
    seed: int = 42,
    download: bool = True,
) -> Tuple[Subset, Subset, list[int], list[int]]:
    full_ds = datasets.FashionMNIST(root=str(root), train=True, download=download)
    images, targets = _raw_to_tensors(full_ds)
    tensor_ds = TensorDataset(images, targets)
    train_idx, val_idx = _make_split_indices(len(tensor_ds), val_size=val_size, seed=seed)
    return Subset(tensor_ds, train_idx), Subset(tensor_ds, val_idx), train_idx, val_idx


def get_train_val_loaders(
    root: str | Path = "data",
    val_size: int = 5000,
    batch_size: int = 128,
    seed: int = 42,
    num_workers: int = 0,
    download: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    train_ds, val_ds, _, _ = get_train_val_datasets(
        root=root, val_size=val_size, seed=seed, download=download
    )
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader


def get_val_uint8(
    root: str | Path = "data",
    val_size: int = 5000,
    seed: int = 42,
    download: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    full_ds = datasets.FashionMNIST(root=str(root), train=True, download=download)
    images, targets = _raw_to_uint8(full_ds)
    _, val_idx = _make_split_indices(len(images), val_size=val_size, seed=seed)
    return images[val_idx], targets[val_idx]


def get_test_uint8(
    root: str | Path = "data",
    download: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load public test set. Reserve for final evaluation/reporting only."""
    test_ds = datasets.FashionMNIST(root=str(root), train=False, download=download)
    return _raw_to_uint8(test_ds)


def get_test_loader(
    root: str | Path = "data",
    batch_size: int = 128,
    num_workers: int = 0,
    download: bool = False,
) -> DataLoader:
    """Load public test set DataLoader. Reserve for final evaluation/reporting only."""
    test_ds = datasets.FashionMNIST(root=str(root), train=False, download=download)
    images, targets = _raw_to_tensors(test_ds)
    return DataLoader(
        TensorDataset(images, targets),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
