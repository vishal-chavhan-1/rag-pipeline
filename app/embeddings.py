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

from .textutil import SYNONYMS, normalize_tokens

HASH_DIM = 1024  # wider: char n-grams need room to avoid collisions


def _hash_index(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.md5(token.encode("utf-8")).digest()
    index = int.from_bytes(digest[:4], "little") % dim
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    return index, sign


class HashingEmbedder:
    name = "hashing"
    dim = HASH_DIM

    def embed(self, text: str) -> list[float]:
        tokens = normalize_tokens(text)
        features = Counter()
        for token in tokens:
            features[token] += 1.0
            # Synonyms share a soft feature so paraphrases land nearby.
            for syn in SYNONYMS.get(token, ()):
                features[f"syn:{syn}"] += 0.35
            # Character 3-grams: one-typo variants stay close in space.
            padded = f"#{token}#"
            for i in range(len(padded) - 2):
                features[f"c:{padded[i:i + 3]}"] += 0.30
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
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/embeddings",
            headers=({} if self.api_key.strip().lower() in ("free","none","anonymous")
                     else {"Authorization": f"Bearer {self.api_key}"}),
            json={"model": self.model, "input": texts},
            timeout=30,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]


class ResilientEmbedder:
    """OpenAI-compatible embeddings with hashing fallback.

    Some free chat providers (e.g. Pollinations) have no embeddings
    endpoint. If the remote call fails, permanently switch to the
    offline hashing embedder instead of crashing ingest/query.
    (Chunks already embedded remotely keep their vectors; cosine()
    returns 0.0 on dimension mismatch and BM25 still ranks them.)
    """

    def __init__(self, primary):
        self.primary = primary
        self.fallback = HashingEmbedder()
        self.name = primary.name
        self.dim = primary.dim

    def embed_many(self, texts):
        if self.primary is not None:
            try:
                return self.primary.embed_many(texts)
            except Exception:
                self.primary = None
                self.name = "hashing (embeddings fallback)"
                self.dim = self.fallback.dim
        return self.fallback.embed_many(texts)

    def embed(self, text):
        return self.embed_many([text])[0]


def get_embedder():
    provider = os.getenv("EMBEDDING_PROVIDER", "").lower()
    if provider == "openai" or (not provider and os.getenv("OPENAI_API_KEY")
                                and os.getenv("USE_OPENAI_EMBEDDINGS") == "1"):
        return ResilientEmbedder(OpenAIEmbedder())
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
