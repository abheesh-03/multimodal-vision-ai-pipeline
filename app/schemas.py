"""Pydantic models for API requests and responses."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    service: str = Field(..., examples=["multimodal-vision-ai-pipeline"])


class TopKItem(BaseModel):
    class_name: str = Field(..., alias="class")
    confidence: float

    model_config = {"populate_by_name": True}


class ModelInfoResponse(BaseModel):
    model_path: str
    model_loaded: bool
    fallback_mode: bool
    class_names: List[str]
    model_version: str
    embedding_dim: int


class TextContextRequest(BaseModel):
    text_context: Optional[str] = None


class VisionResponse(BaseModel):
    image_class: str
    confidence: float
    visual_tags: List[str]
    content_summary: str
    recommended_workflow: str
    model_version: str
    model_status: str
    top_k: List[TopKItem] = Field(default_factory=list)
    embedding_dim: Optional[int] = None


class MultiModalResponse(VisionResponse):
    text_context: Optional[str] = None
