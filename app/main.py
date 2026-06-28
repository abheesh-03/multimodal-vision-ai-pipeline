"""FastAPI entry point for the multi-modal vision pipeline."""
from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.config import SERVICE_NAME, Settings, get_settings
from app.inference import InferenceService
from app.reasoning import reason
from app.schemas import (
    HealthResponse,
    ModelInfoResponse,
    MultiModalResponse,
    TopKItem,
    VisionResponse,
)
from app.utils import open_image_from_bytes


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="Multi-Modal Vision AI Pipeline",
        version=settings.model_version,
        description=(
            "Portfolio-level multi-modal pipeline: PyTorch image classifier + "
            "deterministic text reasoning served via FastAPI."
        ),
    )
    app.state.settings = settings
    app.state.inference = InferenceService(settings)

    def _settings() -> Settings:
        return app.state.settings

    def _inference() -> InferenceService:
        return app.state.inference

    @app.get("/", tags=["meta"])
    def root() -> dict:
        return {
            "service": SERVICE_NAME,
            "docs": "/docs",
            "health": "/health",
            "endpoints": [
                "POST /predict/image",
                "POST /predict/multimodal",
                "GET /model/info",
            ],
        }

    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok", service=SERVICE_NAME)

    @app.get("/model/info", response_model=ModelInfoResponse, tags=["meta"])
    def model_info() -> ModelInfoResponse:
        svc = _inference()
        return ModelInfoResponse(
            model_path=_settings().model_path,
            model_loaded=svc.model_loaded,
            fallback_mode=svc.fallback_mode,
            class_names=svc.class_names,
            model_version=_settings().model_version,
            embedding_dim=svc.embedding_dim,
        )

    def _build_vision_payload(
        file: UploadFile, raw: bytes
    ) -> tuple[VisionResponse, dict]:
        image = open_image_from_bytes(raw)
        if image is None:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
        result = _inference().predict(image, filename=file.filename)
        payload = dict(
            image_class=result.image_class,
            confidence=result.confidence,
            top_k=[TopKItem(**{"class": name, "confidence": conf}) for name, conf in result.top_k],
            embedding_dim=result.embedding_dim,
            model_status=result.model_status,
            model_version=_settings().model_version,
        )
        return result, payload

    @app.post("/predict/image", response_model=VisionResponse, tags=["predict"])
    async def predict_image(file: UploadFile = File(...)) -> VisionResponse:
        raw = await file.read()
        result, payload = _build_vision_payload(file, raw)
        reasoning = reason(result.image_class, result.confidence, text_context=None)
        return VisionResponse(
            visual_tags=reasoning.visual_tags,
            content_summary=reasoning.content_summary,
            recommended_workflow=reasoning.recommended_workflow,
            **payload,
        )

    @app.post("/predict/multimodal", response_model=MultiModalResponse, tags=["predict"])
    async def predict_multimodal(
        file: UploadFile = File(...),
        text_context: Optional[str] = Form(default=None),
    ) -> MultiModalResponse:
        raw = await file.read()
        result, payload = _build_vision_payload(file, raw)
        reasoning = reason(result.image_class, result.confidence, text_context=text_context)
        return MultiModalResponse(
            visual_tags=reasoning.visual_tags,
            content_summary=reasoning.content_summary,
            recommended_workflow=reasoning.recommended_workflow,
            text_context=text_context,
            **payload,
        )

    return app


app = create_app()
