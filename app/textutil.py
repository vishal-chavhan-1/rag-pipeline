"""Shared text helpers: tokenisation and stopwords.

Tokenisation is Unicode-aware: letters, numbers and combining marks
in any script (Latin, Devanagari/Hindi, accented text, ...) form
tokens, so non-English documents are searchable too. An ASCII-only
regex would silently drop e.g. Hindi text from every index.
"""
import unicodedata

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "and",
    "or", "but", "if", "then", "than", "so", "such", "as", "it", "its",
    "this", "that", "these", "those", "i", "you", "he", "she", "we",
    "they", "my", "your", "our", "their", "what", "which", "who", "whom",
    "when", "where", "why", "how", "do", "does", "did", "can", "could",
    "should", "would", "will", "shall", "may", "might", "must", "have",
    "has", "had", "not", "no", "yes", "about", "into", "over", "under",
    "per", "via",
}


def _is_token_char(ch: str) -> bool:
    # Letters, numbers and combining marks (Devanagari vowel signs,
    # accents) belong inside a token; punctuation/space/underscore split.
    return unicodedata.category(ch)[0] in "LNM"


def tokenize(text: str, drop_stopwords: bool = False) -> list[str]:
    tokens, current = [], []
    for ch in (text or "").lower():
        if _is_token_char(ch):
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def content_tokens(text: str) -> list[str]:
    """Tokens with stopwords removed — used for relevance checks."""
    return tokenize(text, drop_stopwords=True)
