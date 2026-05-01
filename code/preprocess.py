"""Text preprocessing helpers."""

from __future__ import annotations

import re
import string

from utils import normalize_whitespace

try:
    from nltk.corpus import stopwords

    EN_STOPWORDS = set(stopwords.words("english"))
except Exception:
    EN_STOPWORDS = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "i",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
PUNCT_TRANSLATION_TABLE = str.maketrans("", "", string.punctuation)
NOISE_WORDS = {"please", "kindly", "hello", "hi", "hey", "thanks", "thank"}


def preprocess_text(text: str) -> tuple[str, str]:
    """Return (cleaned_text, original_text)."""
    if text is None:
        return "", ""

    original = normalize_whitespace(str(text))
    lowered = original.lower()
    no_punctuation = lowered.translate(PUNCT_TRANSLATION_TABLE)
    alpha_numeric_space = re.sub(r"\s+", " ", no_punctuation).strip()
    tokens = [
        tok
        for tok in alpha_numeric_space.split()
        if tok not in EN_STOPWORDS and tok not in NOISE_WORDS
    ]
    cleaned = " ".join(tokens).strip()
    return cleaned, original
