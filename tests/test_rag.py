import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.answers import INSUFFICIENT, answer_question, cited_numbers
from app.bm25 import BM25Index
from app.chunking import chunk_text
from app.embeddings import HashingEmbedder, cosine
from app.main import app
from app.store import InMemoryStore
from evals.evaluate import evaluate, groundedness

client = TestClient(app)
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def make_store():
    store = InMemoryStore(embedder=HashingEmbedder())
    for path in sorted(SAMPLE_DIR.glob("*.md")):
        store.add_document(path.name, path.read_text(encoding="utf-8"))
    return store


def test_chunking_respects_size_and_overlaps():
    text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(60))
    chunks = chunk_text(text, chunk_chars=300, overlap_chars=80)
    assert len(chunks) > 3
    assert all(len(c) <= 380 for c in chunks)  # size + overlap tail
    # Overlap: end of one chunk reappears at the start of the next.
    tail_words = chunks[0].split()[-4:]
    assert any(w in chunks[1] for w in tail_words)


def test_bm25_ranks_exact_term_document_first():
    index = BM25Index()
    index.add("the cat sat on the mat all afternoon")
    index.add("kubernetes pods restart when the liveness probe fails")
    index.add("dogs and cats are common household pets")
    scores = index.scores("kubernetes liveness probe")
    assert scores[1] == max(scores) and scores[1] > 0


def test_hashing_embeddings_similar_text_scores_higher():
    embedder = HashingEmbedder()
    query = embedder.embed("annual leave days for employees")
    similar = embedder.embed("employees receive paid annual leave days")
    unrelated = embedder.embed("kubernetes deployment rolling rollback strategy")
    assert cosine(query, similar) > cosine(query, unrelated)


def test_hybrid_search_finds_expected_document():
    store = make_store()
    hits = store.search("How many days of paid annual leave do employees get?", top_k=3)
    assert hits
    assert hits[0].chunk.doc_name == "company-handbook.md"
    assert hits[0].bm25_score > 0 and hits[0].rrf_score > 0


def test_answer_cites_sources_with_chunk_ids():
    store = make_store()
    hits = store.search("What does the Pro plan cost per month?", top_k=3)
    result = answer_question("What does the Pro plan cost per month?", hits)
    assert result["mode"] == "extractive"
    assert "299" in result["answer"]
    citations = cited_numbers(result["answer"])
    assert citations, "answer must contain [n] citations"
    for n in citations:
        source = result["sources"][n - 1]
        assert source["chunk_id"] and source["doc_name"] == "product-faq.md"


def test_insufficient_context_instead_of_hallucination():
    store = make_store()
    question = "What is the capital city of the planet Mars colony?"
    result = answer_question(question, store.search(question, top_k=3))
    assert result["mode"] == "insufficient_context"
    assert result["answer"] == INSUFFICIENT
    assert result["sources"] == []


def test_api_ingest_then_query_round_trip():
    doc = {"name": "wifi-guide.md",
           "text": "The office wifi password is changed every Monday morning. "
                   "Guests should use the guest network, which needs no password."}
    r = client.post("/documents", json=doc)
    assert r.status_code == 201
    assert r.json()["chunks_indexed"] >= 1

    r = client.post("/query", json={"question": "When is the office wifi password changed?"})
    assert r.status_code == 200
    body = r.json()
    assert "Monday" in body["answer"]
    assert cited_numbers(body["answer"])
    assert body["sources"][0]["doc_name"] == "wifi-guide.md"


def test_api_health_and_sample_docs_loaded():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["chunks"] > 0
    names = {d["name"] for d in client.get("/documents").json()["documents"]}
    assert "company-handbook.md" in names


def test_evals_recall_and_groundedness():
    store = make_store()
    qa_set = json.loads((Path(__file__).resolve().parent.parent
                         / "evals" / "qa_set.json").read_text())
    report = evaluate(qa_set, k=3, search_store=store)
    # 34 labelled questions: one per distinct fact in the 3 sample docs.
    assert report["questions"] == 34
    assert report["hit_rate_at_k"] == 1.0
    assert report["mrr"] == 1.0
    # Regression floor, not perfection: 32/34 at time of writing.
    assert report["answer_term_hit_rate"] >= 0.9
    assert report["mean_groundedness"] >= 0.8
    # Groundedness helper: verbatim cited sentence scores 1.0.
    assert groundedness("Leave is 24 days. [1]",
                        [{"citation": 1, "text": "Leave is 24 days per year."}]) == 1.0


def test_paraphrased_question_never_returns_empty_answer():
    # Regression: best-sentence overlap below the 0.3 cutoff used to
    # filter out every sentence and return "" in extractive mode.
    store = make_store()
    question = "How can a bad production deploy be undone quickly?"
    result = answer_question(question, store.search(question, top_k=3))
    assert result["answer"].strip()
    assert cited_numbers(result["answer"])
