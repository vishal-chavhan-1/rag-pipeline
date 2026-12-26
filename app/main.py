"""RAG Pipeline with Hybrid Search — FastAPI app.

Endpoints:
  GET  /health            service + index status
  POST /documents         ingest {name, text} (text / markdown)
  GET  /documents         list indexed documents
  POST /query             {question, top_k} -> grounded answer + citations
  POST /search            {question, top_k} -> raw ranked chunks (debug)

Runs fully offline with zero API keys. Sample documents in
sample_docs/ are auto-ingested on startup (LOAD_SAMPLE_DOCS=0 disables).
Set OPENAI_API_KEY to upgrade embeddings/answers to OpenAI models.

Run:  uvicorn app.main:app --reload
"""
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .answers import answer_question
from .store import InMemoryStore

app = FastAPI(title="RAG Pipeline with Hybrid Search", version="1.0.0")
store = InMemoryStore()

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def load_sample_docs() -> int:
    if os.getenv("LOAD_SAMPLE_DOCS", "1") == "0" or not SAMPLE_DIR.exists():
        return 0
    total = 0
    for path in sorted(SAMPLE_DIR.glob("*.md")) + sorted(SAMPLE_DIR.glob("*.txt")):
        if path.name not in store.documents:
            total += store.add_document(path.name, path.read_text(encoding="utf-8"))
    return total


load_sample_docs()


MAX_TEXT_CHARS = 2_000_000  # ~2 MB of text; prevents memory DoS


class IngestRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200,
                      examples=["handbook.md"])
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    chunk_chars: int = Field(default=800, ge=50, le=20000)
    overlap_chars: int = Field(default=150, ge=0, le=10000)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        name = value.strip()
        # Names are labels, never filesystem paths — reject traversal,
        # separators and control characters outright.
        if not name or name in {".", ".."} or "/" in name or "\\" in name \
                or any(ord(ch) < 32 for ch in name):
            raise ValueError("name must be a plain document name, e.g. notes.md")
        return name

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


@app.get("/health")
def health():
    return {"status": "ok", **store.stats()}


@app.post("/documents", status_code=201)
def ingest(req: IngestRequest):
    chunks = store.add_document(req.name, req.text,
                                req.chunk_chars, req.overlap_chars)
    if chunks == 0:
        raise HTTPException(422, "No chunkable text in document")
    return {"document": req.name, "chunks_indexed": chunks,
            "total_chunks": len(store.chunks)}


@app.get("/documents")
def list_documents():
    with store._lock:
        items = sorted(store.documents.items())
    return {"documents": [{"name": name, "chunks": count}
                          for name, count in items]}


@app.post("/search")
def search(req: QueryRequest):
    hits = store.search(req.question, top_k=req.top_k)
    return {"question": req.question, "hits": [{
        "chunk_id": h.chunk.chunk_id, "doc_name": h.chunk.doc_name,
        "score": h.score, "dense_score": h.dense_score,
        "bm25_score": h.bm25_score, "rrf_score": h.rrf_score,
        "text": h.chunk.text,
    } for h in hits]}


@app.post("/query")
def query(req: QueryRequest):
    hits = store.search(req.question, top_k=req.top_k)
    result = answer_question(req.question, hits)
    return {"question": req.question, **result}
