"""Feature-extraction helpers built on top of the penultimate-layer embedding.

The embeddings produced here could later be persisted in a vector store
(pgvector, Pinecone, Weaviate, etc.) to power visual similarity search.
That integration is intentionally out of scope for this portfolio project.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch

from src.dataset import DEFAULT_CLASSES, load_image_tensor
from src.model import build_model


def _load_model(model_path: str | Path) -> tuple[torch.nn.Module, List[str], torch.device]:
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint.get("class_names") or list(DEFAULT_CLASSES)
    model = build_model(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, class_names, device


def extract_embedding(image_path: str | Path, model_path: str | Path) -> np.ndarray:
    """Return the embedding vector for ``image_path`` as a 1-D numpy array."""
    model, _, device = _load_model(model_path)
    tensor = load_image_tensor(image_path).to(device)
    with torch.no_grad():
        embedding = model.get_embedding(tensor)
    return embedding.squeeze(0).cpu().numpy()


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors, in ``[-1.0, 1.0]``."""
    a = np.asarray(vec1, dtype=np.float64).ravel()
    b = np.asarray(vec2, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)
