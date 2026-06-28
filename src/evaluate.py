"""Offline evaluation script.

Usage::

    python src/evaluate.py --data_dir data/sample --model_path models/best_model.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.dataset import DatasetUnavailableError, get_dataloaders
from src.model import build_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained vision classifier.")
    parser.add_argument("--data_dir", default="data/sample")
    parser.add_argument("--model_path", default="models/best_model.pt")
    parser.add_argument("--metrics_path", default="models/metrics.json")
    parser.add_argument("--batch_size", type=int, default=16)
    return parser.parse_args()


def _collect_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[List[int], List[int]]:
    model.eval()
    preds: List[int] = []
    truths: List[int] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            batch_preds = logits.argmax(dim=1).cpu().tolist()
            preds.extend(batch_preds)
            truths.extend(labels.tolist())
    return truths, preds


def evaluate(args: argparse.Namespace) -> int:
    model_path = Path(args.model_path)
    if not model_path.is_file():
        print(
            f"No trained model found at '{model_path}'. "
            "Train one first with: python src/train.py --data_dir data/sample"
        )
        return 1

    try:
        bundle = get_dataloaders(args.data_dir, batch_size=args.batch_size)
    except DatasetUnavailableError as exc:
        print(str(exc))
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint.get("class_names", bundle.class_names)
    model = build_model(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["state_dict"])

    y_true, y_pred = _collect_predictions(model, bundle.val_loader, device)
    if not y_true:
        print("Validation split is empty; cannot compute metrics.")
        return 1

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "num_samples": len(y_true),
        "class_names": class_names,
    }

    metrics_path = Path(args.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))
    print(f"Wrote metrics to {metrics_path}")
    return 0


def main() -> int:
    return evaluate(_parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
