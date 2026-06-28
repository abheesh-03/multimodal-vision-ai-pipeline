"""Dataset utilities for the vision pipeline.

Wraps :class:`torchvision.datasets.ImageFolder` with safe defaults and a
graceful failure mode so missing/empty data directories produce a clear
message instead of an opaque traceback.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224

DEFAULT_CLASSES = ("event", "logo", "person", "product")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


class DatasetUnavailableError(RuntimeError):
    """Raised when the configured data directory is missing or empty."""


@dataclass
class DataBundle:
    """Container returned by :func:`get_dataloaders`."""

    train_loader: DataLoader
    val_loader: DataLoader
    class_names: List[str]
    train_size: int
    val_size: int


def get_transforms(train: bool = False) -> transforms.Compose:
    """Return the standard transform pipeline.

    Training uses a light augmentation; evaluation uses a deterministic
    resize + normalize pipeline.
    """
    base: List[object] = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if train:
        base.append(transforms.RandomHorizontalFlip())
    base.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(base)


def _count_images(data_dir: Path) -> int:
    return sum(
        1
        for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def discover_class_names(data_dir: str | Path) -> List[str]:
    """Return sorted class subdirectory names under ``data_dir``."""
    root = Path(data_dir)
    if not root.is_dir():
        return list(DEFAULT_CLASSES)
    classes = sorted(
        p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    return classes or list(DEFAULT_CLASSES)


def get_dataloaders(
    data_dir: str | Path,
    batch_size: int = 16,
    val_split: float = 0.2,
    num_workers: int = 0,
    seed: int = 42,
) -> DataBundle:
    """Build train/validation dataloaders from ``data_dir``.

    Raises :class:`DatasetUnavailableError` when the directory does not exist
    or contains too few images to form both splits.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise DatasetUnavailableError(
            f"Data directory '{root}' does not exist. "
            f"Add images under {root}/<class_name>/ before training."
        )

    total_images = _count_images(root)
    if total_images < 2:
        raise DatasetUnavailableError(
            f"Found {total_images} images under '{root}'. "
            "Add at least 2 images across the class subfolders before training."
        )

    train_dataset = datasets.ImageFolder(str(root), transform=get_transforms(train=True))
    val_dataset = datasets.ImageFolder(str(root), transform=get_transforms(train=False))

    val_size = max(1, int(round(len(train_dataset) * val_split)))
    train_size = len(train_dataset) - val_size
    if train_size < 1:
        train_size, val_size = len(train_dataset) - 1, 1

    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(
        range(len(train_dataset)),
        [train_size, val_size],
        generator=generator,
    )

    train_subset = torch.utils.data.Subset(train_dataset, list(train_indices))
    val_subset = torch.utils.data.Subset(val_dataset, list(val_indices))

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        class_names=list(train_dataset.classes),
        train_size=train_size,
        val_size=val_size,
    )


def load_image_tensor(image_path: str | Path) -> torch.Tensor:
    """Load an image from disk and return a 1xCxHxW tensor."""
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    tensor = get_transforms(train=False)(image)
    return tensor.unsqueeze(0)


def preprocess_pil(image) -> torch.Tensor:
    """Apply the eval transform to a PIL Image and add a batch dim."""
    tensor = get_transforms(train=False)(image.convert("RGB"))
    return tensor.unsqueeze(0)


def safe_get_dataloaders(
    data_dir: str | Path, batch_size: int = 16
) -> Tuple[Optional[DataBundle], Optional[str]]:
    """Return ``(bundle, error_message)`` without raising."""
    try:
        return get_dataloaders(data_dir, batch_size=batch_size), None
    except DatasetUnavailableError as exc:
        return None, str(exc)
