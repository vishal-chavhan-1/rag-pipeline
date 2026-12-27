# RAG Pipeline with Hybrid Search

Answers questions over your documents with grounded, cited responses —
using **hybrid retrieval** (dense embeddings + BM25 keyword search,
fused with Reciprocal Rank Fusion and reranked), not just a single-PDF
chatbot.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![BM25](https://img.shields.io/badge/BM25-from%20scratch-orange)
![pgvector](https://img.shields.io/badge/pgvector-ready-336791)

**Runs fully offline with zero API keys.** A hashing embedder and an
extractive answerer are built in; add an OpenAI key to upgrade
embeddings and answer generation. Sample documents auto-load on
startup so the demo works immediately.

## Why hybrid?

Dense embeddings understand meaning but blur exact terms (error codes,
prices, product names). BM25 nails exact terms but misses paraphrases.
Production RAG systems run both and fuse the rankings — that is what
this project implements, end to end, with no retrieval library:

1. **Ingestion** — sentence-aware chunking with overlap
2. **Dense retrieval** — cosine similarity over embeddings
   (offline hashing embedder, or OpenAI `text-embedding-3-small`)
3. **Sparse retrieval** — BM25 (Okapi) implemented from scratch
4. **Fusion** — Reciprocal Rank Fusion of both rankings
5. **Reranking** — lexical cross-check: query-term coverage,
   exact-phrase bonus, document-title match
6. **Grounded answers** — every claim cited as `[1]`, `[2]` with
   chunk IDs and document names; if nothing relevant is retrieved,
   the API says so instead of hallucinating
7. **Evals** — recall@k, MRR, answer-term hit rate and a
   groundedness (faithfulness) check over a labelled QA set,
   Ragas-style without the heavy dependency

## Quick start

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Ask a question (sample docs are already indexed):

```bash
curl -X POST localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days of paid annual leave do employees get?"}'
```

```json
{
  "question": "How many days of paid annual leave do employees get?",
  "answer": "Every full-time employee receives 24 days of paid annual leave per calendar year. [1]",
  "mode": "extractive",
  "sources": [{"citation": 1, "chunk_id": "company-handbook.md#0-…",
               "doc_name": "company-handbook.md", "score": 0.91, "…": "…"}]
}
```

Ingest your own document (text / Markdown):

```bash
curl -X POST localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"name": "notes.md", "text": "# Notes\nThe deploy window is Sunday 2am."}'
```

Re-ingesting a document with the same `name` replaces the previous
version. Document names must be plain names (no paths). Text is
capped at 2M characters; questions at 4000. Non-English text
(e.g. Hindi/Devanagari) is tokenised and searchable.

Inspect raw retrieval (dense / BM25 / RRF scores per chunk):

```bash
curl -X POST localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"question": "password reset link valid", "top_k": 3}'
```

## Evals

```bash
python -m evals.evaluate --k 3
# hit_rate@k / recall@k, MRR, answer-term hit rate, mean groundedness
```

Labelled set: **34 questions** in `evals/qa_set.json` — one per distinct
fact in the 3 sample documents (11 handbook, 12 engineering onboarding,
11 product FAQ), each with an expected document and expected answer terms
verified against that document. The set is deliberately not padded to a
round number: the sample corpus contains only 34 distinct answerable
facts, so more questions would be duplicate paraphrases of the same facts.

Measured offline (hashing embedder + extractive answerer, `--k 3`):

| Metric | Value |
|---|---|
| hit_rate@3 / recall@3 | 1.000 (34/34, all rank 1) |
| MRR | 1.000 |
| answer-term hit rate | 0.941 (32/34) |
| mean groundedness | 1.000 |

Read hit_rate@3/MRR with the corpus size in mind: 3 documents / 6 chunks
means retrieval is close to saturated, so those two numbers show the
pipeline is wired correctly, not that it would score 1.0 on a large
corpus. The informative signal is answer-term hit rate — the 2 misses are
paraphrased questions ("undo a bad deploy", "export format") where the
right document ranks first but the extractive answerer picks the wrong
sentence. A larger, real corpus is needed before quoting retrieval
metrics as a quality claim.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Docker (API + PostgreSQL/pgvector)

```bash
docker compose up --build   # API :8000, Postgres+pgvector :5432
```

The API uses its in-memory store by default so it runs anywhere with
zero setup. `db/schema.sql` is the production persistence layer:
pgvector HNSW index for dense search plus a GIN full-text index for
sparse search. Qdrant is a drop-in alternative vector store — the
`InMemoryStore` interface in `app/store.py` (`add_document` / `search`)
is what either backend implements.

## Configuration

| Env var | Purpose |
|---|---|
| `LOAD_SAMPLE_DOCS` | `0` disables auto-loading `sample_docs/` |
| `OPENAI_API_KEY` | Enables OpenAI answer generation |
| `EMBEDDING_PROVIDER` | `openai` for `text-embedding-3-small` embeddings |
| `OPENAI_CHAT_MODEL` | Answer model (default `gpt-4o-mini`) |
| `ANSWER_MODE` | `extractive` forces offline extractive answers |
| `USE_OPENAI_EMBEDDINGS` | `1` + key = OpenAI embeddings without setting provider |
| `OPENAI_EMBEDDING_MODEL` | Embedding model (default `text-embedding-3-small`) |
| `POSTGRES_PASSWORD` | docker-compose DB password (dev default; override in `.env`) |

## Architecture

```
ingest ─▶ chunking (overlap) ─▶ embeddings ─┐
                                            ├─▶ store (in-memory / pgvector)
                              BM25 index ───┘
query ─▶ dense ranks ─┐
       └▶ BM25 ranks ─┴─▶ RRF fusion ─▶ rerank ─▶ grounded answer + [citations]
                                                    └─▶ evals: recall@k · MRR · groundedness
```

## Honest limitations

- The offline hashing embedder is a lexical approximation, not a
  neural model — set `EMBEDDING_PROVIDER=openai` for real semantic
  embeddings.
- The reranker is lexical; a neural cross-encoder would slot into
  `InMemoryStore._rerank_score`.
- Ingestion accepts text/Markdown. PDF parsing is intentionally not
  bundled (it needs a heavier dependency) — extract text first, e.g.
  with `pypdf`, and POST the result.
- The in-memory store does not persist across restarts; use the
  pgvector schema for persistence.

## Roadmap

- [ ] pgvector-backed store implementation
- [ ] Neural cross-encoder reranking
- [ ] PDF ingestion endpoint
- [ ] Streaming answers (SSE)
- [ ] Ragas integration for LLM-judged faithfulness
