"""Deterministic request and product classification."""

from __future__ import annotations

from typing import Dict, List

from config import PRODUCT_KEYWORDS, REQUEST_TYPE_KEYWORDS
from utils import keyword_hits

MIN_REQUEST_CONFIDENCE = 0.3


def _best_keyword_match(text: str, keyword_map: Dict[str, List[str]]) -> tuple[str, int, int]:
    """Return the label, hit count, and keyword count for the strongest match."""
    best_label = ""
    best_hit_count = 0
    best_keyword_count = 1

    for label, keywords in keyword_map.items():
        if label == "FAQ":
            continue
        hit_count = len(keyword_hits(text, keywords))
        if hit_count > best_hit_count:
            best_label = label
            best_hit_count = hit_count
            best_keyword_count = max(len(keywords), 1)

    return best_label, best_hit_count, best_keyword_count


def classify_request_type(text: str) -> Dict[str, object]:
    """Classify request type with keyword-hit confidence."""
    normalized = (text or "").lower().strip()
    if not normalized:
        return {"request_type": "FAQ", "confidence": 0.0}

    best_type, hit_count, keyword_count = _best_keyword_match(
        normalized,
        REQUEST_TYPE_KEYWORDS,
    )
    confidence = hit_count / keyword_count
    if confidence < MIN_REQUEST_CONFIDENCE:
        return {"request_type": "FAQ", "confidence": round(confidence, 4)}
    return {"request_type": best_type or "FAQ", "confidence": round(confidence, 4)}


def classify_product_area(text: str) -> Dict[str, object]:
    """Classify product area with keyword-hit confidence."""
    normalized = (text or "").lower().strip()
    if not normalized:
        return {"product_area": "General", "confidence": 0.0}

    best_area, hit_count, keyword_count = _best_keyword_match(
        normalized,
        PRODUCT_KEYWORDS,
    )
    if not hit_count:
        return {"product_area": "General", "confidence": 0.0}

    confidence = hit_count / keyword_count
    return {
        "product_area": best_area or "General",
        "confidence": round(confidence, 4),
    }


def classify_ticket(text: str) -> Dict[str, object]:
    """Return combined request and product classification."""
    request_payload = classify_request_type(text)
    product_payload = classify_product_area(text)
    request_confidence = request_payload["confidence"]
    product_confidence = product_payload["confidence"]
    return {
        "request_type": request_payload["request_type"],
        "product_area": product_payload["product_area"],
        "confidence": request_confidence,
        "request_confidence": request_confidence,
        "product_confidence": product_confidence,
    }
