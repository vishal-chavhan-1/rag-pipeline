-- pgvector schema for persistent hybrid search (PostgreSQL 16 + pgvector).
-- The app ships with an in-memory store so it runs anywhere with zero
-- setup; this schema is the production persistence layer. Dense search
-- uses the HNSW index on `embedding`; sparse search uses the GIN index
-- on the generated tsvector (PostgreSQL full-text ranking stands in for
-- BM25, or keep the app-side BM25 index over the same rows).
--
-- NOTE: embedding dimension must match your embedder:
--   hashing fallback = 512, OpenAI text-embedding-3-small = 1536.
-- Change vector(512) below if you switch embedders, and never mix
-- vectors from different embedders in one table.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    chunk_id    TEXT NOT NULL UNIQUE,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    doc_name    TEXT NOT NULL,
    chunk_index INT NOT NULL,
    text        TEXT NOT NULL,
    embedding   vector(512) NOT NULL,
    text_search tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Dense retrieval: approximate nearest neighbours, cosine distance.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Sparse retrieval: full-text keyword search.
CREATE INDEX IF NOT EXISTS chunks_text_search_gin
    ON chunks USING gin (text_search);

CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id);

-- Example hybrid query (dense + sparse, fused with Reciprocal Rank Fusion
-- in the application layer, exactly like app/store.py):
--
--   SELECT chunk_id, doc_name, text,
--          1 - (embedding <=> $1::vector) AS dense_score
--   FROM chunks ORDER BY embedding <=> $1::vector LIMIT 30;
--
--   SELECT chunk_id, doc_name, text,
--          ts_rank(text_search, plainto_tsquery('english', $2)) AS sparse_score
--   FROM chunks
--   WHERE text_search @@ plainto_tsquery('english', $2)
--   ORDER BY sparse_score DESC LIMIT 30;
