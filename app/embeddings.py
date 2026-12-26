"""Embeddings.

Default (zero API keys, fully offline): a hashing embedder — tokens and
token bigrams are hashed into a fixed-size vector with sublinear TF
weighting and L2 normalisation. It is a lexical-semantic approximation,
not a neural model, but it makes dense cosine retrieval work anywhere.

Optional: set OPENAI_API_KEY (and EMBEDDING_PROVIDER=openai) to use
OpenAI text-embedding-3-small instead. Vectors from different providers
must never be mixed in one index, so the provider is chosen once.
"""
import hashlib
import math
import os
from collections import Counter

import httpx

from .textutil import tokenize

HASH_DIM = 512


def _hash_index(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.md5(token.encode("utf-8")).digest()
    index = int.from_bytes(digest[:4], "little") % dim
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    return index, sign


class HashingEmbedder:
    name = "hashing"
    dim = HASH_DIM

    def embed(self, text: str) -> list[float]:
        tokens = tokenize(text)
        features = Counter(tokens)
        for a, b in zip(tokens, tokens[1:]):
            features[f"{a} {b}"] += 0.5  # bigrams carry phrase signal
        vec = [0.0] * self.dim
        for token, count in features.items():
            index, sign = _hash_index(token, self.dim)
            vec[index] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class OpenAIEmbedder:
    name = "openai"
    dim = 1536  # text-embedding-3-small

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("OPENAI_EMBEDDING_MODEL",
                                        "text-embedding-3-small")
        self.api_key = os.getenv("OPENAI_API_KEY", "")

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not set")
        resp = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": texts},
            timeout=30,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]


def get_embedder():
    provider = os.getenv("EMBEDDING_PROVIDER", "").lower()
    if provider == "openai" or (not provider and os.getenv("OPENAI_API_KEY")
                                and os.getenv("USE_OPENAI_EMBEDDINGS") == "1"):
        return OpenAIEmbedder()
    return HashingEmbedder()


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if not na or not nb:
        return 0.0
    return dot / (na * nb)
