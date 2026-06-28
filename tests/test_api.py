"""End-to-end tests for the FastAPI service in fallback (no-trained-model) mode."""
from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app


def _png_bytes(color: tuple[int, int, int] = (200, 100, 50)) -> bytes:
    image = Image.new("RGB", (64, 64), color=color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        model_path=str(tmp_path / "missing_model.pt"),
        class_names_path=str(tmp_path / "missing_class_names.json"),
        model_version="test-v0",
    )
    app = create_app(settings)
    return TestClient(app)


def test_health_returns_ok(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"]


def test_root_returns_service_metadata(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["service"]
    assert "/health" in body["health"]


def test_model_info_reports_fallback_when_no_checkpoint(client: TestClient):
    response = client.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["fallback_mode"] is True
    assert body["model_loaded"] is False
    assert body["class_names"]
    assert body["embedding_dim"] > 0


def test_predict_image_returns_fallback_metadata(client: TestClient):
    response = client.post(
        "/predict/image",
        files={"file": ("logo_sponsor.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["image_class"] == "logo"
    assert body["model_status"] == "fallback_no_trained_model"
    assert body["recommended_workflow"] == "sponsor_asset_review"
    assert "logo" in body["visual_tags"]


def test_predict_multimodal_includes_text_context(client: TestClient):
    response = client.post(
        "/predict/multimodal",
        files={"file": ("event_celebration.png", _png_bytes(), "image/png")},
        data={"text_context": "Championship celebration after final match"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["image_class"] == "event"
    assert body["text_context"].startswith("Championship")
    assert "championship" in body["visual_tags"]
    assert body["model_status"] == "fallback_no_trained_model"


def test_predict_image_rejects_non_image_payload(client: TestClient):
    response = client.post(
        "/predict/image",
        files={"file": ("notes.txt", b"this is not an image", "text/plain")},
    )
    assert response.status_code == 400
