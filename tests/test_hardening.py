"""Regression tests from the bug-free audit (15+ checks)."""
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from app.answers import answer_question
from app.embeddings import HashingEmbedder
from app.main import app
from app.store import InMemoryStore
from app.textutil import tokenize

client = TestClient(app, raise_server_exceptions=False)


def test_invalid_chunk_params_return_422_not_500():
    for payload in ({"chunk_chars": 0}, {"chunk_chars": -5},
                    {"overlap_chars": -1}, {"chunk_chars": 10}):
        r = client.post("/documents", json={
            "name": "bad.md", "text": "hello world, some real text.", **payload})
        assert r.status_code == 422, payload


def test_blank_question_and_blank_text_rejected():
    assert client.post("/query", json={"question": "   "}).status_code == 422
    assert client.post("/documents", json={
        "name": "x.md", "text": "   \n "}).status_code == 422


def test_path_traversal_and_blank_doc_names_rejected():
    for name in ("../../etc/passwd", "a/b.md", "a\\b.md", "   ", ".."):
        r = client.post("/documents", json={
            "name": name, "text": "secret banana protocol details."})
        assert r.status_code == 422, name


def test_reingest_replaces_instead_of_duplicating():
    doc = {"name": "dup-regression.md",
           "text": "The zebra migration happens in June every year."}
    assert client.post("/documents", json=doc).status_code == 201
    assert client.post("/documents", json=doc).status_code == 201
    hits = client.post("/search", json={
        "question": "zebra migration June", "top_k": 10}).json()["hits"]
    mine = [h for h in hits if h["doc_name"] == "dup-regression.md"]
    assert len(mine) == 1
    # Updated version replaces old content.
    client.post("/documents", json={
        "name": "dup-regression.md",
        "text": "The zebra migration now happens in September."})
    answer = client.post("/query", json={
        "question": "When does the zebra migration happen?"}).json()
    assert "September" in answer["answer"]


def test_hindi_unicode_document_is_searchable():
    assert tokenize("कर्मचारियों को छुट्टी") == ["कर्मचारियों", "को", "छुट्टी"]
    store = InMemoryStore(embedder=HashingEmbedder())
    store.add_document(
        "hindi.md",
        "कर्मचारियों को हर साल चौबीस दिन की छुट्टी मिलती है। "
        "कार्यालय सुबह नौ बजे खुलता है।")
    result = answer_question(
        "कर्मचारियों को कितने दिन की छुट्टी मिलती है?",
        store.search("कर्मचारियों को कितने दिन की छुट्टी मिलती है?", top_k=3))
    assert result["mode"] == "extractive"
    assert "छुट्टी" in result["answer"]


def test_top_k_edge_cases():
    store = InMemoryStore(embedder=HashingEmbedder())
    for i in range(5):
        store.add_document(f"d{i}.md", f"alpha document number {i} with beta.")
    assert store.search("alpha", top_k=0) == []
    assert store.search("alpha", top_k=-1) == []
    assert len(store.search("alpha", top_k=999)) <= 5
    assert store.search(None) == []
    assert store.search("   ") == []
    # API layer also validates.
    assert client.post("/query", json={
        "question": "alpha", "top_k": 0}).status_code == 422
    assert client.post("/query", json={
        "question": "alpha", "top_k": -1}).status_code == 422


def test_query_before_any_ingest_is_insufficient_context():
    store = InMemoryStore(embedder=HashingEmbedder())
    result = answer_question("anything?", store.search("anything?"))
    assert result["mode"] == "insufficient_context"
    assert result["sources"] == []


def test_very_long_document_ingests_and_searches():
    store = InMemoryStore(embedder=HashingEmbedder())
    text = "The quick brown fox jumps over the lazy dog. " * 3000
    chunks = store.add_document("long.md", text)
    assert chunks > 100
    assert store.search("quick brown fox", top_k=3)


def test_concurrent_ingest_and_search_no_crashes():
    store = InMemoryStore(embedder=HashingEmbedder())
    for i in range(10):
        store.add_document(f"seed{i}.md", f"seed {i} alpha beta gamma topic{i}.")

    def work(i):
        if i % 2:
            return len(store.search("alpha topic3", top_k=5))
        return store.add_document(
            f"conc{i}.md", f"concurrent {i} zebra{i} alpha migration.")

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(work, range(200)))  # raises on any crash
    assert len(results) == 200
    assert len(store.chunks) == len(store.bm25)
    assert store.stats()["chunks"] == len(store.chunks)


def test_citations_always_point_at_real_sources():
    store = InMemoryStore(embedder=HashingEmbedder())
    store.add_document("phrase.md",
                       "Employees get annual leave days every year.")
    store.add_document("other.md", "The cafeteria serves lunch at noon.")
    result = answer_question(
        "annual leave days", store.search("annual leave days", top_k=5))
    from app.answers import cited_numbers
    for n in cited_numbers(result["answer"]):
        assert 1 <= n <= len(result["sources"])
        assert result["sources"][n - 1]["chunk_id"]
