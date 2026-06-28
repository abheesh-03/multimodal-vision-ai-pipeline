"""Runtime configuration for the FastAPI service."""
from __future__ import annotations

import os
from dataclasses import dataclass


SERVICE_NAME = "multimodal-vision-ai-pipeline"


@dataclass(frozen=True)
class Settings:
    model_path: str = os.getenv("MODEL_PATH", "models/best_model.pt")
    class_names_path: str = os.getenv("CLASS_NAMES_PATH", "models/class_names.json")
    model_version: str = os.getenv("MODEL_VERSION", "local-cnn-v1")
    app_host: str = os.getenv("APP_HOST", "0.0.0.0")
    app_port: int = int(os.getenv("APP_PORT", "8000"))


def get_settings() -> Settings:
    return Settings()
