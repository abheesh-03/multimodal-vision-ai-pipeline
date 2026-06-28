"""Single-image CLI prediction.

Usage::

    python src/predict.py --image_path data/examples/sample.jpg \
        --model_path models/best_model.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

from src.dataset import DEFAULT_CLASSES, load_image_tensor
from src.model import build_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single-image prediction.")
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--model_path", default="models/best_model.pt")
    parser.add_argument("--top_k", type=int, default=3)
    return parser.parse_args()


def predict_image(
    image_path: str | Path,
    model_path: str | Path,
    top_k: int = 3,
) -> Dict[str, object]:
    image_path = Path(image_path)
    model_path = Path(model_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Train one first or run the API in fallback mode."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    class_names: List[str] = checkpoint.get("class_names") or list(DEFAULT_CLASSES)

    model = build_model(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    tensor = load_image_tensor(image_path).to(device)
    with torch.no_grad():
        logits, embedding = model.forward_with_embedding(tensor)
        probs = F.softmax(logits, dim=1)[0]

    actual_k = min(top_k, probs.shape[0])
    top_probs, top_indices = torch.topk(probs, k=actual_k)
    top_k_payload = [
        {"class": class_names[int(idx)], "confidence": float(prob)}
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist())
    ]

    best_idx = int(probs.argmax().item())
    return {
        "image_path": str(image_path),
        "predicted_class": class_names[best_idx],
        "confidence": float(probs[best_idx].item()),
        "top_k": top_k_payload,
        "embedding_dim": int(embedding.shape[1]),
    }


def main() -> int:
    args = _parse_args()
    try:
        result = predict_image(args.image_path, args.model_path, top_k=args.top_k)
    except FileNotFoundError as exc:
        print(str(exc))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
