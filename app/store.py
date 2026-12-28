"""In-memory chunk store with hybrid search.

Retrieval pipeline (the same shape production RAG systems use):
  1. Dense retrieval   — cosine similarity over embeddings
  2. Sparse retrieval  — BM25 keyword scores
  3. Fusion            — Reciprocal Rank Fusion (RRF) of both rankings
  4. Reranking         — lexical cross-check of the fused shortlist:
                         query-term coverage, exact-phrase bonus and
                         document-title match, blended with the RRF score

For persistence at scale, db/schema.sql provides the pgvector schema
(PostgreSQL + pgvector); Qdrant is a drop-in alternative vector store.
The store interface below (add_document / search) is what a pgvector
or Qdrant backend would implement.
"""
import hashlib
import re
import threading
from dataclasses import dataclass, field

from .bm25 import BM25Index
from .chunking import chunk_text
from .embeddings import cosine, get_embedder
from .textutil import coverage, normalize_tokens, tokenize

RRF_K = 60  # standard Reciprocal Rank Fusion constant


@dataclass
class Chunk:
    chunk_id: str
    doc_name: str
    text: str
    embedding: list[float] = field(default_factory=list)


@dataclass
class SearchHit:
    chunk: Chunk
    score: float          # final blended score after reranking
    dense_score: float
    bm25_score: float
    rrf_score: float


def _ranks(scores: list[float]) -> dict[int, int]:
    """index -> rank (1-based), best first. Zero scores get no rank."""
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return {idx: rank + 1 for rank, idx in enumerate(order) if scores[idx] > 0}


class InMemoryStore:
    def __init__(self, embedder=None):
        self.embedder = embedder or get_embedder()
        self.chunks: list[Chunk] = []
        self.bm25 = BM25Index()
        self.documents: dict[str, int] = {}  # doc_name -> chunk count
        self._lock = threading.RLock()  # FastAPI serves requests in threads

    # -- ingestion -----------------------------------------------------
    def add_document(self, doc_name: str, text: str,
                     chunk_chars: int = 800, overlap_chars: int = 150) -> int:
        """Index a document. Re-ingesting the same name REPLACES the
        old version (no duplicate chunks / chunk_ids)."""
        pieces = chunk_text(text or "", chunk_chars, overlap_chars)
        if not pieces:
            return 0
        embeddings = self.embedder.embed_many(pieces)
        new_chunks = []
        for i, (piece, embedding) in enumerate(zip(pieces, embeddings)):
            digest = hashlib.sha1(f"{doc_name}:{i}:{piece[:64]}".encode()).hexdigest()[:8]
            new_chunks.append(Chunk(
                chunk_id=f"{doc_name}#{i}-{digest}",
                doc_name=doc_name, text=piece, embedding=embedding))
        with self._lock:
            if doc_name in self.documents:
                self.chunks = [c for c in self.chunks if c.doc_name != doc_name]
                self.bm25 = BM25Index()
                for chunk in self.chunks:
                    self.bm25.add(chunk.text)
            for chunk in new_chunks:
                self.chunks.append(chunk)
                self.bm25.add(chunk.text)
            self.documents[doc_name] = len(new_chunks)
        return len(new_chunks)

    # -- retrieval -----------------------------------------------------
    def search(self, query: str, top_k: int = 5,
               candidate_pool: int = 30) -> list[SearchHit]:
        if top_k is None or top_k <= 0 or not query or not query.strip():
            return []
        with self._lock:
            return self._search_locked(query, top_k, candidate_pool)

    def _search_locked(self, query, top_k, candidate_pool):
        if not self.chunks:
            return []
        candidate_pool = max(top_k, candidate_pool or 0)
        query_vec = self.embedder.embed(query)
        dense = [cosine(query_vec, c.embedding) for c in self.chunks]
        sparse = self.bm25.scores(query)
        dense_ranks = _ranks(dense)
        sparse_ranks = _ranks(sparse)

        # Reciprocal Rank Fusion of the two rankings.
        fused: dict[int, float] = {}
        for idx in set(dense_ranks) | set(sparse_ranks):
            # Weighted RRF: BM25 (exact terms/numbers) is the more
            # reliable signal offline; dense adds paraphrase recall.
            score = 0.0
            if idx in dense_ranks:
                score += 0.85 / (RRF_K + dense_ranks[idx])
            if idx in sparse_ranks:
                score += 1.15 / (RRF_K + sparse_ranks[idx])
            fused[idx] = score

        shortlist = sorted(fused, key=lambda i: fused[i], reverse=True)[:candidate_pool]
        max_rrf = max((fused[i] for i in shortlist), default=1.0) or 1.0

        hits = []
        for idx in shortlist:
            chunk = self.chunks[idx]
            rerank = self._rerank_score(query, chunk)
            final = 0.6 * (fused[idx] / max_rrf) + 0.4 * rerank
            hits.append(SearchHit(chunk=chunk, score=round(final, 4),
                                  dense_score=round(dense[idx], 4),
                                  bm25_score=round(sparse[idx], 4),
                                  rrf_score=round(fused[idx], 6)))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    @staticmethod
    def _rerank_score(query: str, chunk: Chunk) -> float:
        """Lexical reranker: stem/synonym/fuzzy query coverage, exact
        phrase, heading-context match, and number/entity agreement.
        (A neural cross-encoder would slot in here.)"""
        cov, _missing = coverage(query, chunk.text)
        phrase = 1.0 if query.strip().lower() in chunk.text.lower() else 0.0
        # Heading context is the chunk prefix before the first ". "
        heading = chunk.text.split(". ", 1)[0]
        heading_cov, _ = coverage(query, heading)
        title_tokens = set(tokenize(re.sub(r"[-_.]", " ", chunk.doc_name)))
        q_tokens = set(normalize_tokens(query))
        title = (len(q_tokens & {t for t in title_tokens}) / len(q_tokens)
                 if q_tokens else 0.0)
        # Numbers in the question (prices, limits, versions) must be
        # present in the chunk; a mismatch is strong negative evidence.
        q_numbers = set(re.findall(r"\d+(?:\.\d+)?", query))
        number = 0.0
        if q_numbers:
            chunk_numbers = set(re.findall(r"\d+(?:\.\d+)?", chunk.text))
            number = len(q_numbers & chunk_numbers) / len(q_numbers)
        return (0.62 * cov + 0.13 * heading_cov + 0.10 * phrase
                + 0.10 * number + 0.05 * title)

    def stats(self) -> dict:
      with self._lock:
        return {"documents": len(self.documents),
                "chunks": len(self.chunks),
                "embedder": self.embedder.name,
                "document_names": sorted(self.documents)}
