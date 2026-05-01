"""Advanced validation with soft scoring instead of hard blocking."""

from __future__ import annotations

import re
from typing import Dict, List

from utils import extract_keywords
from config import FORCE_ESCALATION_KEYWORDS


def filter_by_intent(query: str, chunks: List[str]) -> List[str]:
    """Hard-filter chunks by intent phrase (verb+noun) before scoring; eliminates obvious mismatches."""
    verbs = r"\b(restore|cancel|reset|reschedule|recover|report|access|login|remove|block|verify|recover)\b"
    nouns = r"\b(account|access|test|assessment|password|refund|transaction|charge|payment)\b"

    verb_match = re.search(verbs, query.lower())
    noun_match = re.search(nouns, query.lower())

    intent_words = set()
    if verb_match:
        intent_words.add(verb_match.group(1))
    if noun_match:
        intent_words.add(noun_match.group(1))

    if not intent_words:
        return chunks

    filtered = [
        chunk for chunk in chunks if any(word in chunk.lower() for word in intent_words)
    ]
    return filtered if filtered else chunks


def rerank(
    query: str, docs: List[Dict[str, object]], action_verbs: set[str] | None = None
) -> List[Dict[str, object]]:
    """Re-rank by intent overlap; soft penalty (not hard blocking) for missing action verb."""
    if action_verbs is None:
        action_verbs = {
            "restore", "cancel", "reset", "dispute", "recover", "remove", 
            "block", "reschedule", "recover",
        }

    query_keywords = extract_keywords(query)
    query_lower = query.lower()
    has_action_verb = any(verb in query_lower for verb in action_verbs)

    for doc in docs:
        chunk_lower = str(doc.get("chunk", "")).lower()
        chunk_keywords = extract_keywords(doc.get("chunk", ""))

        intent_overlap = (
            len(query_keywords & chunk_keywords) / len(query_keywords)
            if query_keywords
            else 0
        )
        has_action_in_chunk = (
            any(verb in chunk_lower for verb in action_verbs) if has_action_verb else True
        )

        # Soft scoring: base score + intent bonus, NO hard penalties
        reranked_score = (doc.get("final_score", 0) * 0.6) + (intent_overlap * 0.4)
        if not has_action_in_chunk and has_action_verb:
            reranked_score *= 0.75  # Soft penalty (not 0.5)

        doc["reranked_score"] = round(reranked_score, 4)
        doc["relevance_flag"] = reranked_score > 0.20  # Lower threshold

    docs.sort(key=lambda x: x.get("reranked_score", 0), reverse=True)
    return docs


def soft_score(
    similarity: float, overlap: float, domain_aligned: bool
) -> int:
    """Soft scoring: allocate points instead of hard blocking. Score >= 3 → ANSWER."""
    score = 0

    if similarity >= 0.18:
        score += 2
    elif similarity >= 0.10:
        score += 1

    if overlap >= 0.25:
        score += 2
    elif overlap >= 0.15:
        score += 1

    if domain_aligned:
        score += 1

    return score


def validate_response(response: str, query: str, source_chunk: str) -> bool:
    """Relax: require at least 1 meaningful keyword overlap (not 3). Allow reasonable answers."""
    query_keywords = extract_keywords(query)
    response_keywords = extract_keywords(response)

    overlap_count = len(query_keywords & response_keywords)
    if overlap_count >= 1:
        return True

    return False


def is_sensitive(text: str, request_type: str = "", product_area: str = "") -> bool:
    """MINIMAL: only force escalate for fraud/stolen/unauthorized (no soft blocking)."""
    text_lower = text.lower()
    
    # Only check FORCE_ESCALATION_KEYWORDS for hard escalation
    for keyword in FORCE_ESCALATION_KEYWORDS:
        if re.search(rf"\b{re.escape(keyword.lower())}\b", text_lower):
            return True

    return False


def confidence_tier(
    semantic_score: float, tfidf_score: float, relevance_flag: bool
) -> str:
    """Soft tier assignment: HIGH/MEDIUM/LOW based on scores, not hard thresholds."""
    if semantic_score > 0.55 and tfidf_score > 0.30 and relevance_flag:
        return "HIGH"
    elif semantic_score > 0.35 and relevance_flag:
        return "MEDIUM"
    else:
        return "LOW"

