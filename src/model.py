"""Small CNN classifier with a penultimate-layer embedding hook.

The model is intentionally compact so it trains quickly on a CPU with a
small portfolio dataset, while still exposing the pieces that a recruiter or
interviewer expects to see: convolution, pooling, dropout, a fully connected
trunk, and a way to extract feature embeddings before the final classifier.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


EMBEDDING_DIM = 128


class VisionClassifier(nn.Module):
    """Three-block CNN with a 128-d embedding before the classifier head."""

    def __init__(self, num_classes: int = 4, embedding_dim: int = EMBEDDING_DIM) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(128, embedding_dim)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def _trunk(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = self.global_pool(x)
        return torch.flatten(x, 1)

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return the penultimate-layer embedding for ``x``."""
        features = self._trunk(x)
        embedding = F.relu(self.fc1(features))
        return embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedding = self.get_embedding(x)
        return self.classifier(self.dropout(embedding))

    def forward_with_embedding(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits, embedding)`` in a single forward pass."""
        embedding = self.get_embedding(x)
        logits = self.classifier(self.dropout(embedding))
        return logits, embedding


def build_model(num_classes: int = 4) -> VisionClassifier:
    return VisionClassifier(num_classes=num_classes)
