"""Sanity checks for tensor shapes coming out of the classifier."""
from __future__ import annotations

import torch

from src.model import EMBEDDING_DIM, build_model


def test_forward_pass_returns_class_logits():
    model = build_model(num_classes=4)
    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 4)


def test_embedding_has_expected_dimension():
    model = build_model(num_classes=4)
    x = torch.randn(3, 3, 224, 224)
    embedding = model.get_embedding(x)
    assert embedding.shape == (3, EMBEDDING_DIM)


def test_forward_with_embedding_returns_both():
    model = build_model(num_classes=4)
    x = torch.randn(1, 3, 224, 224)
    logits, embedding = model.forward_with_embedding(x)
    assert logits.shape == (1, 4)
    assert embedding.shape == (1, EMBEDDING_DIM)
