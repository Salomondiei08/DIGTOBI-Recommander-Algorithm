"""Text normalization and tokenization utilities."""

from __future__ import annotations

import re
import string
from typing import Iterable, List, Sequence, Tuple

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem.porter import PorterStemmer


stemmer = PorterStemmer()
PUNCT_PATTERN = re.compile(f"[{re.escape(string.punctuation)}]")


def clean_token(token: str) -> str:
    """Lowercase, strip punctuation and stem a token."""

    token = token.lower()
    token = PUNCT_PATTERN.sub(" ", token)
    token = token.strip()
    if not token or token in ENGLISH_STOP_WORDS or len(token) <= 2:
        return ""
    return stemmer.stem(token)


def tokenize(text: str) -> List[str]:
    """Full preprocessing pipeline: lowercase, punctuation removal, stopword removal, stemming."""

    text = text or ""
    text = PUNCT_PATTERN.sub(" ", text.lower())
    tokens = [clean_token(tok) for tok in text.split()]
    return [tok for tok in tokens if tok]


def preprocess_documents(texts: Sequence[str]) -> Tuple[List[str], List[List[str]]]:
    """Preprocess a sequence of raw documents into cleaned text and token lists."""

    cleaned: List[str] = []
    tokens: List[List[str]] = []
    for text in texts:
        tok = tokenize(text)
        cleaned.append(" ".join(tok))
        tokens.append(tok)
    return cleaned, tokens
