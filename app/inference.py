"""Image inference with a graceful fallback when no trained model exists."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from app.config import Settings
from app.utils import load_class_names
from src.dataset import DEFAULT_CLASSES, preprocess_pil
from src.model import EMBEDDING_DIM, build_model


FALLBACK_KEYWORDS = {
    "event": ("event", "game", "match", "celebration", "crowd", "press", "ceremony"),
    "person": ("person", "player", "athlete", "coach", "staff", "fan", "portrait"),
    "logo": ("logo", "sponsor", "mark", "brand", "badge", "wordmark"),
    "product": ("product", "merch", "merchandise", "shoe", "jersey", "ball", "equipment"),
}


@dataclass
class InferenceResult:
    image_class: str
    confidence: float
    top_k: List[Tuple[str, float]]
    embedding_dim: int
    model_status: str


class InferenceService:
    """Wraps the PyTorch classifier with a deterministic fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model: Optional[torch.nn.Module] = None
        self._fallback_mode: bool = True
        self._embedding_dim: int = EMBEDDING_DIM
        self._class_names: List[str] = list(DEFAULT_CLASSES)
        self._load()

    def _load(self) -> None:
        model_path = Path(self.settings.model_path)
        if not model_path.is_file():
            self._fallback_mode = True
            self._model = None
            self._class_names = load_class_names(
                self.settings.class_names_path, list(DEFAULT_CLASSES)
            )
            return

        checkpoint = torch.load(model_path, map_location=self.device)
        class_names = checkpoint.get("class_names")
        if not class_names:
            class_names = load_class_names(
                self.settings.class_names_path, list(DEFAULT_CLASSES)
            )
        self._class_names = list(class_names)
        model = build_model(num_classes=len(self._class_names)).to(self.device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        self._model = model
        self._embedding_dim = int(getattr(model, "embedding_dim", EMBEDDING_DIM))
        self._fallback_mode = False

    @property
    def class_names(self) -> List[str]:
        return list(self._class_names)

    @property
    def fallback_mode(self) -> bool:
        return self._fallback_mode

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def predict(
        self, image: Image.Image, filename: Optional[str] = None, top_k: int = 3
    ) -> InferenceResult:
        if self._model is None:
            return self._fallback_predict(filename, top_k=top_k)

        tensor = preprocess_pil(image).to(self.device)
        with torch.no_grad():
            logits, embedding = self._model.forward_with_embedding(tensor)
            probs = F.softmax(logits, dim=1)[0]

        actual_k = min(top_k, probs.shape[0])
        top_probs, top_indices = torch.topk(probs, k=actual_k)
        top_k_payload = [
            (self._class_names[int(idx)], float(prob))
            for prob, idx in zip(top_probs.tolist(), top_indices.tolist())
        ]
        best_idx = int(probs.argmax().item())
        return InferenceResult(
            image_class=self._class_names[best_idx],
            confidence=float(probs[best_idx].item()),
            top_k=top_k_payload,
            embedding_dim=int(embedding.shape[1]),
            model_status="ok",
        )

    def _fallback_predict(self, filename: Optional[str], top_k: int) -> InferenceResult:
        lowered = (filename or "").lower()
        chosen: Optional[str] = None
        for class_name in self._class_names:
            keywords = FALLBACK_KEYWORDS.get(class_name, (class_name,))
            if any(keyword in lowered for keyword in keywords):
                chosen = class_name
                break
        if chosen is None:
            chosen = self._class_names[0] if self._class_names else "event"

        confidence = 0.5
        names = self._class_names or list(DEFAULT_CLASSES)
        ranked = [(name, confidence if name == chosen else (1.0 - confidence) / max(1, len(names) - 1))
                  for name in names]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return InferenceResult(
            image_class=chosen,
            confidence=confidence,
            top_k=ranked[:top_k],
            embedding_dim=self._embedding_dim,
            model_status="fallback_no_trained_model",
        )
