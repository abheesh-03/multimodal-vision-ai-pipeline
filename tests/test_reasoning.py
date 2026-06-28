"""Tests for the deterministic reasoning layer."""
from __future__ import annotations

from app.reasoning import LOW_CONFIDENCE_THRESHOLD, WORKFLOW_BY_CLASS, reason


def test_event_class_routes_to_content_tagging_review():
    result = reason("event", 0.92)
    assert result.recommended_workflow == WORKFLOW_BY_CLASS["event"]
    assert "event" in result.visual_tags


def test_person_class_routes_to_athlete_or_staff_review():
    result = reason("person", 0.87)
    assert result.recommended_workflow == WORKFLOW_BY_CLASS["person"]


def test_logo_and_product_routes():
    assert reason("logo", 0.7).recommended_workflow == WORKFLOW_BY_CLASS["logo"]
    assert reason("product", 0.7).recommended_workflow == WORKFLOW_BY_CLASS["product"]


def test_low_confidence_falls_back_to_manual_review():
    result = reason("event", LOW_CONFIDENCE_THRESHOLD - 0.01)
    assert result.recommended_workflow == "manual_review_queue"
    assert "low_confidence" in result.visual_tags


def test_text_context_enriches_tags_and_summary():
    result = reason("event", 0.92, text_context="Championship celebration after final match")
    assert "championship" in result.visual_tags
    assert "celebration" in result.visual_tags
    assert "Championship celebration" in result.content_summary


def test_unknown_class_falls_back_to_default_workflow():
    result = reason("mystery", 0.9)
    assert result.recommended_workflow == "manual_review_queue"
    assert "mystery" in result.visual_tags
