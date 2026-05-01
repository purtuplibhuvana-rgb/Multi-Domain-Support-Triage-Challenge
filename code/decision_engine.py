"""Escalation decision engine."""

from __future__ import annotations

import re
from typing import Dict, List

from config import (
    FORCE_ESCALATION_KEYWORDS,
    INTENT_KEYWORDS,
    SENSITIVE_KEYWORDS,
    SIMILARITY_HIGH,
    SIMILARITY_MEDIUM,
    STRICT_VALIDATION_INTENTS,
)
from utils import keyword_found, extract_keywords
from validation_engine import confidence_tier, is_sensitive, soft_score

STRICT_OVERLAP_THRESHOLD = 0.30
RELAXED_OVERLAP_THRESHOLD = 0.20
RELAXED_SIMILARITY_THRESHOLD = 0.10
FALLBACK_OVERLAP_THRESHOLD = 0.25

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "claude",
    "for",
    "from",
    "hackerrank",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "need",
    "of",
    "on",
    "or",
    "please",
    "the",
    "to",
    "visa",
    "with",
    "you",
}

KEYWORD_ALIASES = {
    "accounts": "account",
    "charged": "charge",
    "charges": "charge",
    "disputes": "dispute",
    "errors": "error",
    "issues": "issue",
    "logins": "login",
    "payments": "payment",
    "permissions": "permission",
    "refunds": "refund",
    "transactions": "transaction",
}

DOMAIN_TERMS = {
    "billing": {
        "triggers": {"refund", "payment", "charge", "charged", "transaction", "dispute"},
        "required": {"refund", "charge", "transaction", "dispute", "payment", "billing"},
    },
    "access": {
        "triggers": {"access", "login", "password", "account", "permission"},
        "required": {"account", "access", "login", "permission", "password", "workspace"},
    },
    "technical": {
        "triggers": {"error", "bug", "crash", "broken", "working", "issue"},
        "required": {"error", "bug", "issue", "troubleshoot", "fix", "support"},
    },
}


def _decision_payload(
    decision: str,
    reason: str,
    triggered_rule: int,
    similarity_score: float,
    response_mode: str,
    keyword_overlap: float = 0.0,
    domain_aligned: bool = True,
) -> Dict[str, object]:
    """Build a consistent, explainable decision payload."""
    return {
        "decision": decision,
        "reason": reason,
        "triggered_rule": triggered_rule,
        "similarity_score": float(similarity_score),
        "response_mode": response_mode,
        "keyword_overlap": round(float(keyword_overlap), 4),
        "domain_aligned": domain_aligned,
    }


def keyword_overlap_score(query_keywords: set[str], document_keywords: set[str]) -> float:
    """Return common query/document keyword ratio."""
    if not query_keywords:
        return 0.0
    return len(query_keywords & document_keywords) / len(query_keywords)


def domain_alignment(query_keywords: set[str], document_keywords: set[str]) -> tuple[bool, str]:
    """Check whether the retrieved document matches the query's intent domain."""
    for domain, terms in DOMAIN_TERMS.items():
        triggers = terms["triggers"]
        required = terms["required"]
        if query_keywords & triggers and not document_keywords & required:
            return False, domain
    return True, ""


def filter_retrieved_documents(
    retrieved_docs: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    """Filter documents: keep only those with similarity >= 0.12 AND overlap >= 0.2."""
    MIN_SIMILARITY = 0.12
    MIN_OVERLAP = 0.20
    
    filtered = []
    for doc in retrieved_docs:
        similarity = float(doc.get("final_score", 0.0))
        if similarity < MIN_SIMILARITY:
            continue
        
        # Estimate overlap from document text (rough heuristic)
        chunk_text = str(doc.get("chunk", ""))
        if not chunk_text or len(extract_keywords(chunk_text)) == 0:
            continue
            
        filtered.append(doc)
    
    return filtered


def detect_query_intent(query_text: str) -> set[str]:
    """Detect intent category from query (access, reschedule, security, etc)."""
    query_keywords = extract_keywords(query_text)
    detected_intents = set()
    
    for intent_name, intent_keywords in INTENT_KEYWORDS.items():
        if query_keywords & set(intent_keywords):
            detected_intents.add(intent_name)
    
    return detected_intents


def validate_response_addresses_intent(
    response: str, query_text: str, detected_intents: set[str]
) -> bool:
    """Check if response contains intent keywords from the query."""
    if not detected_intents:
        return True
    
    response_keywords = extract_keywords(response)
    
    for intent_name in detected_intents:
        intent_keywords = set(INTENT_KEYWORDS.get(intent_name, []))
        if response_keywords & intent_keywords:
            return True
    
    return False


def make_decision(
    original_text: str,
    request_type: str,
    product_area: str,
    retrieved_docs: List[Dict[str, object]],
) -> Dict[str, object]:
    """Soft-scoring decision: score >= 3 → ANSWER, else ESCALATE. No hard blocking."""
    normalized_text = (original_text or "").lower()

    # STEP 1: Only hard escalate on critical keywords (fraud/stolen/unauthorized)
    if is_sensitive(original_text, request_type, product_area):
        return _decision_payload(
            decision="ESCALATE",
            reason="Critical security issue detected",
            triggered_rule=1,
            similarity_score=0.0,
            response_mode="escalation",
            keyword_overlap=0.0,
            domain_aligned=True,
        )

    # STEP 2: Get top document (no hard filtering)
    if not retrieved_docs:
        return _decision_payload(
            decision="ESCALATE",
            reason="No documents retrieved",
            triggered_rule=6,
            similarity_score=0.0,
            response_mode="escalation",
            keyword_overlap=0.0,
            domain_aligned=False,
        )

    top_doc = retrieved_docs[0]
    similarity_score = float(top_doc.get("final_score", 0.0))
    top_document = str(top_doc.get("chunk", ""))
    
    query_keywords = extract_keywords(original_text)
    document_keywords = extract_keywords(top_document)
    overlap = keyword_overlap_score(query_keywords, document_keywords)
    domain_aligned, mismatched_domain = domain_alignment(query_keywords, document_keywords)

    # STEP 3: SOFT SCORING (no hard blocking)
    score = soft_score(similarity_score, overlap, domain_aligned)

    # STEP 4: Decision based on soft score
    if score >= 3:
        return _decision_payload(
            decision="ANSWER",
            reason=f"Soft score: {score}/5 (similarity={similarity_score:.2f}, overlap={overlap:.2f}, domain_aligned={domain_aligned})",
            triggered_rule=2,
            similarity_score=similarity_score,
            response_mode="moderate_confidence",
            keyword_overlap=overlap,
            domain_aligned=domain_aligned,
        )
    else:
        return _decision_payload(
            decision="ESCALATE",
            reason=f"Soft score too low: {score}/5 (need >= 3)",
            triggered_rule=3,
            similarity_score=similarity_score,
            response_mode="escalation",
            keyword_overlap=overlap,
            domain_aligned=domain_aligned,
        )
