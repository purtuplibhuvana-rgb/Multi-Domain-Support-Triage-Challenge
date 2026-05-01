"""Shared constants and helpers for support triage pipeline."""

from __future__ import annotations

import os
import re
from datetime import date
from typing import Dict, Iterable, List, Tuple

# Paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SCRAPED_CORPUS_DIR = os.path.join(DATA_DIR, "scraped_corpus")
TICKETS_CSV_PATH = os.path.join(DATA_DIR, "support_tickets.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
OUTPUT_CSV_PATH = os.path.join(OUTPUT_DIR, "output.csv")
LOG_PATH = os.path.join(OUTPUT_DIR, "log.txt")

SCRAPE_TIMEOUT_SECONDS = 12
MAX_ARTICLES_PER_SITE = 30
SCRAPE_DELAY_SECONDS = 0.5

SCRAPE_URLS: Dict[str, str] = {
    "HackerRank": "https://support.hackerrank.com/",
    "Claude": "https://support.claude.com/en/",
    "Visa": "https://www.visa.co.in/support.html",
}

def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace and strip edges."""
    return re.sub(r"\s+", " ", text or "").strip()


def keyword_found(text: str, keywords: Iterable[str]) -> bool:
    """Case-insensitive keyword match with word-boundary-aware regex."""
    haystack = text.lower()
    for keyword in keywords:
        if re.search(rf"\b{re.escape(keyword.lower())}\b", haystack):
            return True
    return False


def keyword_hits(text: str, keywords: Iterable[str]) -> List[str]:
    """Return matched keywords (case-insensitive)."""
    haystack = text.lower()
    hits: List[str] = []
    for keyword in keywords:
        if re.search(rf"\b{re.escape(keyword.lower())}\b", haystack):
            hits.append(keyword)
    return hits


def extract_keywords(text: str) -> set[str]:
    """Extract meaningful lowercase keywords for intent validation (moved from decision_engine to avoid circular import)."""
    STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "claude", "for", "from",
        "hackerrank", "how", "i", "in", "is", "it", "me", "my", "need", "of", "on", "or",
        "please", "the", "to", "visa", "with", "you",
    }
    KEYWORD_ALIASES = {
        "accounts": "account", "charged": "charge", "charges": "charge", "disputes": "dispute",
        "errors": "error", "issues": "issue", "logins": "login", "payments": "payment",
        "permissions": "permission", "refunds": "refund", "transactions": "transaction",
    }
    
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9/-]*", (text or "").lower())
    keywords = set()
    for token in tokens:
        cleaned = token.strip("-/")
        if len(cleaned) <= 2 or cleaned in STOPWORDS:
            continue
        keywords.add(KEYWORD_ALIASES.get(cleaned, cleaned))
    return keywords


def split_into_sentences(text: str) -> List[str]:
    """
    Basic deterministic sentence splitter.
    Keeps behavior local and avoids additional model inference.
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]


def chunk_text(text: str, max_tokens: int = 350, overlap_tokens: int = 50) -> List[str]:
    """Split long text into overlapping token chunks."""
    tokens = (text or "").split()
    if not tokens:
        return []

    chunks: List[str] = []
    step = max(1, max_tokens - overlap_tokens)
    for start in range(0, len(tokens), step):
        chunk = " ".join(tokens[start : start + max_tokens]).strip()
        if chunk:
            chunks.append(chunk)
        if start + max_tokens >= len(tokens):
            break
    return chunks


def detect_columns(columns: Iterable[str]) -> Tuple[str, str]:
    """Auto-detect ticket_id and issue_text columns by name."""
    cols = list(columns)
    lowered = [c.lower().strip() for c in cols]

    id_markers = ["ticket_id", "ticket id", "id", "ticket", "#"]
    text_markers = ["issue", "issue_text", "text", "description", "query", "message", "content"]

    id_col = ""
    text_col = ""

    for marker in id_markers:
        for idx, name in enumerate(lowered):
            if marker in name:
                id_col = cols[idx]
                break
        if id_col:
            break

    for marker in text_markers:
        for idx, name in enumerate(lowered):
            if marker in name:
                text_col = cols[idx]
                break
        if text_col:
            break

    if not text_col:
        text_col = cols[0] if cols else ""
    if id_col and text_col == id_col and len(cols) > 1:
        for candidate in cols:
            if candidate != id_col:
                text_col = candidate
                break
    return id_col, text_col


def corpus_cache_is_fresh(directory: str) -> bool:
    """True when corpus directory has .txt files written today."""
    if not os.path.isdir(directory):
        return False
    txt_files = [f for f in os.listdir(directory) if f.lower().endswith(".txt")]
    if not txt_files:
        return False
    today = date.today()
    for filename in txt_files:
        file_path = os.path.join(directory, filename)
        modified = date.fromtimestamp(os.path.getmtime(file_path))
        if modified != today:
            return False
    return True


def ensure_directories() -> None:
    """Create required directories if they are missing."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(SCRAPED_CORPUS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
