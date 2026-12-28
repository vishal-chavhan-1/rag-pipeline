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

1. **Ingestion** — heading-scoped, sentence-aware chunking with overlap
   (each chunk carries its `Title > Heading` context)
2. **Dense retrieval** — cosine similarity over embeddings
   (offline hashing embedder, or OpenAI `text-embedding-3-small`)
3. **Sparse retrieval** — BM25 (Okapi) implemented from scratch
4. **Fusion** — Reciprocal Rank Fusion of both rankings
5. **Reranking** — lexical cross-check: stem/synonym/typo-tolerant
   query coverage, heading match, exact-phrase and number agreement.
   Retrieval normalises tokens (stemming-lite + synonym expansion +
   one-typo fuzzy matching) so "vacation", "WFH" and "pasword" still
   find the right chunk, and questions whose distinctive terms are
   absent from the corpus get an explicit insufficient-context reply
   instead of an answer to a different question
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
python -m evals.evaluate --hard
# harder held-out set: paraphrases, synonyms, typos, negation,
# multi-fact and no-answer questions (evals/qa_hard.json)
```

Measured offline (hashing embedder + extractive answers, 5 sample
docs, 2026-12-28):

| Set | hit@1 | hit@3 | MRR | Answer correct | No-answer correct |
|---|---|---|---|---|---|
| `qa_set.json` (6 Q) | 1.000 | 1.000 | 1.000 | 1.000 | — |
| `qa_hard.json` (35 answerable + 8 no-answer) | 0.971 | 1.000 | 0.986 | 0.971 | 1.000 |

Before the accuracy pass (stemming/synonym/fuzzy matching,
heading-scoped chunking, char n-gram embeddings, calibrated
no-answer refusal), the hard set scored hit@1 0.886, answer-correct
0.800 and no-answer 0.125. The one remaining hard-set miss is a
ranking nit: "Pro version history" ranks the support-SLA doc (which
states the same 90-day fact) above the product FAQ, so the answer is
still correct.

## Free providers (no credit card)

The `openai` provider speaks the OpenAI-compatible API, so any free
compatible provider works via `OPENAI_BASE_URL` — no code change:

| Provider | `OPENAI_BASE_URL` | Key | Model example |
|---|---|---|---|
| [Pollinations](https://pollinations.ai) | `https://text.pollinations.ai` | none — use `free` | `openai` |
| [OVHcloud AI Endpoints](https://www.ovhcloud.com/en/public-cloud/ai-endpoints/) | `https://oai.endpoints.kepler.ai.cloud.ovh.net/v1` | none — use `free` (anonymous, ~2 req/min/model) | `Qwen3.8-27B` |
| [Kilo Gateway](https://kilo.ai) | `https://api.kilo.ai/api/gateway` | none — use `free` | `kilo-auto/free` |
| [Groq](https://console.groq.com) | `https://api.groq.com/openai/v1` | free signup key | `llama-3.3-70b-versatile` |
| [OpenRouter](https://openrouter.ai) | `https://openrouter.ai/api/v1` | free signup key | any `:free` model |
| [Gemini AI Studio](https://aistudio.google.com) | `https://generativelanguage.googleapis.com/v1beta/openai/` | free signup key | `gemini-2.0-flash` |

Zero-signup demo with Pollinations (verified live):

```bash
OPENAI_BASE_URL=https://text.pollinations.ai OPENAI_API_KEY=free \
  OPENAI_CHAT_MODEL=openai uvicorn app.main:app --reload
```

Honest note: free tiers are rate-limited and can be slow; Pollinations'
anonymous tier is for demos, not production traffic. For real use,
get a free Groq/OpenRouter/Gemini key or use a paid provider.
Note: Pollinations has no embeddings endpoint — leave embeddings on
the offline hashing embedder (default), or the resilient embedder
falls back to hashing automatically if the remote call fails.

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
| `OPENAI_API_KEY` | Enables LLM answer generation (any non-empty string, e.g. `free`, for keyless providers) |
| `OPENAI_BASE_URL` | OpenAI-compatible endpoint (default `https://api.openai.com/v1`; see Free providers) |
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
