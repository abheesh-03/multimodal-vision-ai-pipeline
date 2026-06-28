"""Deterministic reasoning over the vision classifier's output.

A real product would route here through an LLM. Keeping the layer rule-based
makes the project runnable offline and easy to reason about in interviews.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


WORKFLOW_BY_CLASS = {
    "event": "content_tagging_review",
    "person": "athlete_or_staff_review",
    "logo": "sponsor_asset_review",
    "product": "merchandise_asset_review",
}

BASE_TAGS = {
    "event": ["event", "crowd", "sports", "media"],
    "person": ["person", "portrait", "sports", "media"],
    "logo": ["logo", "branding", "sponsor", "graphic"],
    "product": ["product", "merchandise", "commerce", "media"],
}

SUMMARIES = {
    "event": "Sports event image likely related to a live or post-game moment.",
    "person": "Person-centric image, likely an athlete, coach, or staff member.",
    "logo": "Brand or sponsor logo asset suitable for graphics workflows.",
    "product": "Product or merchandise image suitable for commerce listings.",
}

DEFAULT_WORKFLOW = "manual_review_queue"
DEFAULT_SUMMARY = "Image classified by the vision model; route through the default review queue."

TEXT_TAG_HINTS = (
    ("championship", "championship"),
    ("final", "final"),
    ("press", "press_conference"),
    ("celebration", "celebration"),
    ("training", "training"),
    ("merch", "merchandise"),
    ("sponsor", "sponsor"),
    ("game", "game"),
    ("match", "match"),
    ("season", "season"),
    ("highlight", "highlight"),
)

LOW_CONFIDENCE_THRESHOLD = 0.4


@dataclass
class ReasoningResult:
    visual_tags: List[str]
    content_summary: str
    recommended_workflow: str


def _dedupe(items: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for item in items:
        if item and item not in seen:
            out.append(item)
            seen.add(item)
    return out


def _text_tags(text_context: Optional[str]) -> List[str]:
    if not text_context:
        return []
    lowered = text_context.lower()
    return [tag for keyword, tag in TEXT_TAG_HINTS if keyword in lowered]


def reason(
    image_class: str,
    confidence: float,
    text_context: Optional[str] = None,
) -> ReasoningResult:
    """Combine the predicted class, confidence, and optional text into metadata."""
    base_tags = list(BASE_TAGS.get(image_class, [image_class]))
    base_tags.extend(_text_tags(text_context))

    if confidence < LOW_CONFIDENCE_THRESHOLD:
        base_tags.append("low_confidence")
        workflow = "manual_review_queue"
    else:
        workflow = WORKFLOW_BY_CLASS.get(image_class, DEFAULT_WORKFLOW)

    summary = SUMMARIES.get(image_class, DEFAULT_SUMMARY)
    if text_context:
        snippet = text_context.strip()
        if snippet:
            summary = f"{summary} Context: {snippet}"

    return ReasoningResult(
        visual_tags=_dedupe(base_tags),
        content_summary=summary,
        recommended_workflow=workflow,
    )
