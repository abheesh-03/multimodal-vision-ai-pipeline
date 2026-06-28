"""Shared helpers for the FastAPI layer."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List, Optional

from PIL import Image, UnidentifiedImageError


def load_class_names(class_names_path: str | Path, fallback: List[str]) -> List[str]:
    """Load ordered class names from JSON, falling back to ``fallback``."""
    path = Path(class_names_path)
    if not path.is_file():
        return list(fallback)
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return list(fallback)
    if isinstance(data, list) and all(isinstance(x, str) for x in data) and data:
        return data
    return list(fallback)


def open_image_from_bytes(content: bytes) -> Optional[Image.Image]:
    """Decode raw bytes into a PIL Image, returning ``None`` on failure."""
    try:
        return Image.open(io.BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return None
