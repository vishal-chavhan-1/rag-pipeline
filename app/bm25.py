"""BM25 (Okapi) sparse retrieval, implemented from scratch.

BM25 is the keyword half of hybrid search: it is very good at exact
terms (error codes, product names, IDs) that dense embeddings blur.
"""
import math
from collections import Counter

from .textutil import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = []
        self.doc_freq: Counter = Counter()
        self.avg_len = 0.0
        self._total_len = 0

    def add(self, text: str) -> int:
        tokens = tokenize(text)
        self.doc_tokens.append(tokens)
        for token in set(tokens):
            self.doc_freq[token] += 1
        self._total_len += len(tokens)
        self.avg_len = self._total_len / max(1, len(self.doc_tokens))
        return len(self.doc_tokens) - 1

    def _idf(self, token: str) -> float:
        n_docs = len(self.doc_tokens)
        df = self.doc_freq.get(token, 0)
        # Robertson/Spärck Jones idf, floored at a small positive value.
        return max(0.01, math.log(1 + (n_docs - df + 0.5) / (df + 0.5)))

    def scores(self, query: str) -> list[float]:
        """BM25 score of every indexed document for `query`."""
        query_tokens = tokenize(query)
        results = []
        for tokens in self.doc_tokens:
            if not tokens:
                results.append(0.0)
                continue
            freqs = Counter(tokens)
            doc_len = len(tokens)
            score = 0.0
            for token in query_tokens:
                tf = freqs.get(token, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * doc_len / (self.avg_len or 1))
                score += self._idf(token) * (tf * (self.k1 + 1)) / denom
            results.append(score)
        return results

    def __len__(self) -> int:
        return len(self.doc_tokens)
