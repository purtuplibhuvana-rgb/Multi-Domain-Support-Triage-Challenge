"""Structured per-ticket logger."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List

from config import SIMILARITY_HIGH, SIMILARITY_MEDIUM
from utils import LOG_PATH


def _clean_preview(text: str, limit: int = 180) -> str:
    """Return a compact single-line document preview for logs."""
    preview = " ".join(str(text or "").split())
    if len(preview) <= limit:
        return preview
    return f"{preview[: limit - 3]}..."


def log_ticket(
    ticket_id: str,
    cleaned_text: str,
    request_type_confidence: float,
    request_type: str,
    product_area: str,
    product_confidence: float,
    retrieved_docs: List[Dict[str, object]],
    decision: str,
    reason: str,
    triggered_rule: int,
    similarity_score: float,
    decision_path: str,
    response: str,
    keyword_overlap: float = 0.0,
    domain_aligned: bool = True,
) -> None:
    """Append clean, structured ticket processing details to the log file."""
    separator = "=" * 72
    section_separator = "-" * 72
    lines = [
        separator,
        "TICKET",
        section_separator,
        f"Ticket ID              : {ticket_id}",
        f"Timestamp              : {datetime.now().isoformat(timespec='seconds')}",
        f"Cleaned Input          : {cleaned_text}",
        section_separator,
        "CLASSIFICATION",
        section_separator,
        f"Request Type           : {request_type}",
        f"Request Confidence     : {request_type_confidence:.4f}",
        f"Product Area           : {product_area}",
        f"Product Confidence     : {product_confidence:.4f}",
        section_separator,
        "RETRIEVAL",
        section_separator,
        "Top 3 Documents:",
    ]

    if retrieved_docs:
        for idx, doc in enumerate(retrieved_docs[:3], start=1):
            source = str(doc.get("source") or "source_missing")
            tfidf_score = float(doc.get("tfidf_score", 0.0))
            semantic_score = float(doc.get("semantic_score", 0.0))
            final_score = float(doc.get("final_score", 0.0))
            snippet = _clean_preview(str(doc.get("chunk", "")))
            lines.extend(
                [
                    f"  {idx}. Source             : {source}",
                    f"     TF-IDF Score        : {tfidf_score:.4f}",
                    f"     Semantic Score      : {semantic_score:.4f}",
                    f"     Final Score         : {final_score:.4f}",
                    f"     Preview             : {snippet}",
                ]
            )
    else:
        lines.append("  None")

    lines.extend(
        [
            f"Final Similarity Score : {similarity_score:.4f}",
            f"Keyword Overlap        : {keyword_overlap:.4f}",
            f"Domain Aligned         : {domain_aligned}",
            f"Thresholds             : high>={SIMILARITY_HIGH:.2f}, medium>={SIMILARITY_MEDIUM:.2f}",
            section_separator,
            "DECISION",
            section_separator,
            f"Decision               : {decision}",
            f"Reason                 : {reason}",
            f"Rule Trigger           : {triggered_rule}",
            f"Decision Path          : {decision_path}",
            f"Response               : {response}",
            separator,
            "",
        ]
    )

    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
