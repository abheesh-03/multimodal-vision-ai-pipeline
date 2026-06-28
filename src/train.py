"""Training entry point for the vision classifier.

Usage::

    python src/train.py --data_dir data/sample --epochs 5 --batch_size 16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torch.optim import Adam

from src.dataset import DatasetUnavailableError, get_dataloaders
from src.model import build_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the vision classifier.")
    parser.add_argument("--data_dir", default="data/sample", help="Path to ImageFolder root.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--model_dir", default="models", help="Where to write checkpoints.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> Tuple[float, float]:
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_correct = 0
    total_seen = 0

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item()) * images.size(0)
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_seen += images.size(0)

    if total_seen == 0:
        return 0.0, 0.0
    return total_loss / total_seen, total_correct / total_seen


def train(args: argparse.Namespace) -> int:
    torch.manual_seed(args.seed)

    try:
        bundle = get_dataloaders(args.data_dir, batch_size=args.batch_size, seed=args.seed)
    except DatasetUnavailableError as exc:
        print(str(exc))
        print(
            "Not enough training images found. "
            f"Add images under {args.data_dir}/<class_name>/ before training."
        )
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=len(bundle.class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.lr)

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    best_path = model_dir / "best_model.pt"
    class_names_path = model_dir / "class_names.json"

    class_names_path.write_text(json.dumps(bundle.class_names, indent=2))

    best_val_acc = -1.0
    print(
        f"Training on {bundle.train_size} images, validating on {bundle.val_size}. "
        f"Classes: {bundle.class_names}"
    )

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = _run_epoch(model, bundle.train_loader, criterion, optimizer, device)
        val_loss, val_acc = _run_epoch(model, bundle.val_loader, criterion, None, device)
        print(
            f"epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_names": bundle.class_names,
                    "num_classes": len(bundle.class_names),
                },
                best_path,
            )
            print(f"  saved new best checkpoint -> {best_path} (val_acc={val_acc:.4f})")

    print(f"Done. Best validation accuracy: {best_val_acc:.4f}")
    return 0


def main() -> int:
    return train(_parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
