"""Grounded response generation."""

from __future__ import annotations

import re
from typing import Dict, List

from decision_engine import (
    DOMAIN_TERMS,
    detect_query_intent,
    validate_response_addresses_intent,
)
from utils import split_into_sentences, extract_keywords
from validation_engine import validate_response as validate_response_strict

ESCALATION_RESPONSE = (
    "This issue requires further review. A support specialist will assist you shortly."
)

UNWANTED_PHRASES = {
    "help center",
    "skip to main content",
    "all collections",
    "api docs",
    "release notes",
}

MENU_PHRASES = {
    "submit a request",
    "academy",
    "product updates",
    "contact support",
    "sign in",
    "log in",
    "home",
    "menu",
}

NAVIGATION_BLOB_PHRASES = {
    "knowledge base",
    "privacy policy",
    "terms of service",
    "resources",
    "pricing",
    "free trial",
    "powered by",
    "customer stories",
    "news room",
    "get started",
}

LANGUAGE_WORDS = {
    "english",
    "francais",
    "français",
    "french",
    "deutsch",
    "german",
    "espanol",
    "español",
    "spanish",
    "italiano",
    "italian",
    "portugues",
    "português",
    "portuguese",
    "nederlands",
    "polski",
    "japanese",
    "korean",
    "chinese",
}


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-zÀ-ÿ]+", text))


def _normalize_for_compare(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _contains_language_list(text: str) -> bool:
    tokens = re.findall(r"[A-Za-zÀ-ÿ]+", text.lower())
    return sum(1 for token in tokens if token in LANGUAGE_WORDS) >= 3


def _is_menu_like(line: str) -> bool:
    normalized = _normalize_for_compare(line)
    if not normalized:
        return True
    if normalized in MENU_PHRASES:
        return True
    if "skip to main content" in normalized:
        return True
    if any(phrase in normalized for phrase in UNWANTED_PHRASES) and _word_count(line) <= 12:
        return True
    if re.search(r"https?://|www\.", line, flags=re.IGNORECASE):
        return True
    if _contains_language_list(line):
        return True
    if _word_count(line) <= 8 and not re.search(r"[.!?]$", line):
        return True
    return False


def _is_noise_sentence(sentence: str) -> bool:
    normalized = _normalize_for_compare(sentence)
    if not normalized:
        return True
    if any(phrase in normalized for phrase in UNWANTED_PHRASES):
        return True
    if normalized in MENU_PHRASES:
        return True
    if re.search(r"https?://|www\.", sentence, flags=re.IGNORECASE):
        return True
    return _contains_language_list(sentence)


def _looks_like_navigation_blob(text: str) -> bool:
    normalized = _normalize_for_compare(text)
    nav_hits = sum(1 for phrase in NAVIGATION_BLOB_PHRASES if phrase in normalized)
    article_hits = len(re.findall(r"\b\d+\s+articles\b", normalized))
    return nav_hits + article_hits >= 5


def _remove_duplicate_phrases(text: str) -> str:
    """Collapse repeated adjacent phrases and headers in flattened scraped text."""
    text = re.sub(r"\b(.{8,80}?)\s+\1\b", r"\1", text, flags=re.IGNORECASE)
    parts = [part.strip() for part in re.split(r"\s*[|>»›]\s*", text) if part.strip()]
    deduped_parts: List[str] = []
    seen = set()
    for part in parts:
        key = _normalize_for_compare(part)
        if key in seen:
            continue
        seen.add(key)
        deduped_parts.append(part)
    return " ".join(deduped_parts) if deduped_parts else text


def _clean_sentence(sentence: str) -> str:
    sentence = re.sub(r"https?://\S+|www\.\S+", " ", sentence)
    sentence = re.sub(r"[^\w\s.,!?;:'()/-]", " ", sentence, flags=re.UNICODE)
    sentence = re.sub(r"\s+", " ", sentence).strip(" -:;")
    return sentence


def clean_text(text: str) -> str:
    """Return 2-3 concise, meaningful sentences from retrieved support text."""
    if not text:
        return ""

    cleaned_lines: List[str] = []
    seen_lines = set()
    for raw in str(text).splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line or _is_menu_like(line):
            continue

        key = _normalize_for_compare(line)
        if key in seen_lines:
            continue
        seen_lines.add(key)
        cleaned_lines.append(line)

    compact = " ".join(cleaned_lines)
    compact = _remove_duplicate_phrases(compact)
    compact = re.sub(r"https?://\S+|www\.\S+", " ", compact)
    compact = re.sub(
        r"\b(help center|skip to main content|all collections|api docs|release notes)\b",
        " ",
        compact,
        flags=re.IGNORECASE,
    )
    compact = re.sub(
        r"\b(submit a request|academy|product updates|sign in|log in|menu)\b",
        " ",
        compact,
        flags=re.IGNORECASE,
    )
    compact = re.sub(r"^.*?\bLast updated\b[^.?!]*?\bago\s+", "", compact, flags=re.IGNORECASE)
    compact = re.sub(r"[|>»›]+", " ", compact)
    compact = re.sub(r"\s+", " ", compact).strip()
    if _looks_like_navigation_blob(compact):
        return ""

    meaningful_sentences: List[str] = []
    seen_sentences = set()
    for sentence in split_into_sentences(compact):
        cleaned_sentence = _clean_sentence(sentence)
        if not cleaned_sentence:
            continue
        if _word_count(cleaned_sentence) < 5:
            continue
        if _is_noise_sentence(cleaned_sentence):
            continue

        key = _normalize_for_compare(cleaned_sentence)
        if key in seen_sentences:
            continue
        seen_sentences.add(key)
        meaningful_sentences.append(cleaned_sentence)
        if len(meaningful_sentences) == 3:
            break

    return " ".join(meaningful_sentences)


def _relevant_sentences(cleaned_text: str, query_text: str) -> List[str]:
    """Select 1-2 cleaned sentences that share query intent keywords."""
    query_keywords = extract_keywords(query_text)
    if not query_keywords:
        return []

    required_domain_terms = set()
    for terms in DOMAIN_TERMS.values():
        if query_keywords & terms["triggers"]:
            required_domain_terms |= terms["required"]

    scored_sentences: List[tuple[int, str]] = []
    for sentence in split_into_sentences(cleaned_text):
        sentence_keywords = extract_keywords(sentence)
        if required_domain_terms and not sentence_keywords & required_domain_terms:
            continue
        overlap_count = len(sentence_keywords & query_keywords)
        if overlap_count:
            scored_sentences.append((overlap_count, sentence))

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    return [sentence for _, sentence in scored_sentences[:2]]


def response_contains_query_keyword(response: str, query_text: str) -> bool:
    """True when the final answer contains at least one meaningful query keyword."""
    query_keywords = extract_keywords(query_text)
    if not query_keywords:
        return False
    response_keywords = extract_keywords(response)
    return bool(query_keywords & response_keywords)


def _is_generic_response(response: str) -> bool:
    """Detect if response is too generic or unrelated (e.g., 'Visit support center')."""
    generic_patterns = [
        r"visit\s+(our\s+)?support\s+center",
        r"refer\s+to\s+(the\s+)?documentation",
        r"contact\s+support",
        r"contact\s+us",
        r"help\s+center",
        r"knowledge\s+base",
        r"please\s+(visit|see|check)\s+",
    ]
    
    response_lower = response.lower()
    for pattern in generic_patterns:
        if re.search(pattern, response_lower):
            return True
    
    return False


def validate_response_quality(response: str, query_text: str) -> bool:
    """Validate response is not generic and addresses query intent."""
    if _is_generic_response(response):
        return False
    
    detected_intents = detect_query_intent(query_text)
    return validate_response_addresses_intent(response, query_text, detected_intents)


def compose_response(
    decision: str,
    response_mode: str,
    retrieved_docs: List[Dict[str, object]],
    query_text: str = "",
) -> str:
    """Compose safe response from cleaned retrieved content."""
    if decision == "ESCALATE":
        return ESCALATION_RESPONSE

    for doc in retrieved_docs:
        extracted = clean_text(str(doc.get("chunk", "")))
        source_chunk = str(doc.get("chunk", ""))
        relevant = _relevant_sentences(extracted, query_text)
        if relevant:
            answer_text = " ".join(relevant)
            if response_mode == "moderate_confidence":
                response = (
                    "Based on available support documentation, here is relevant guidance: "
                    f"{answer_text}"
                )
            elif response_mode == "low_confidence":
                response = (
                    "This may be related to your query. Based on support documentation: "
                    f"{answer_text}"
                )
            else:
                response = f"Based on our support documentation: {answer_text}"

            # PROBLEM 2 FIX: Stricter validation (3+ overlaps + near-verbatim in source)
            if validate_response_strict(response, query_text, source_chunk):
                return response

    return ESCALATION_RESPONSE
