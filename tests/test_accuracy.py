"""Accuracy regressions: paraphrase/synonym/typo retrieval, heading
chunking, near-miss no-answer refusal, and the hard held-out eval."""
import json
from pathlib import Path

from app.answers import answer_question
from app.chunking import chunk_text
from app.embeddings import HashingEmbedder
from app.store import InMemoryStore
from app.textutil import coverage, stem
from evals.evaluate import evaluate_hard

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def make_store():
    store = InMemoryStore(embedder=HashingEmbedder())
    for path in sorted(SAMPLE_DIR.glob("*.md")):
        store.add_document(path.name, path.read_text(encoding="utf-8"))
    return store


def ask(store, question):
    return answer_question(question, store.search(question, top_k=5))


def test_stemming_converges_variants():
    assert stem("requests") == stem("request")
    assert stem("monthly") == stem("month")
    assert stem("carried") == stem("carry")
    assert stem("employees") == stem("employee")


def test_synonym_and_paraphrase_questions_answer():
    store = make_store()
    assert "24 days" in ask(store, "How much vacation time do staff get?")["answer"]
    assert "three days" in ask(store, "Can I work from home, and how often?")["answer"]
    assert "Markdown" in ask(store, "In what format can I download my notes?")["answer"]


def test_typo_questions_answer():
    store = make_store()
    assert "30 minutes" in ask(store, "I forgot my pasword, how long is the reset link valid?")["answer"]
    assert "one approving review" in ask(store, "How many approving reviws does a PR need?")["answer"]


def test_near_miss_no_answer_refused():
    store = make_store()
    for q in ("How many days of maternity leave are provided?",
              "How many sick days do employees get per year?",
              "Does Nimbus Notes offer a student discount?",
              "How much is the joining bonus for engineers?"):
        assert ask(store, q)["mode"] == "insufficient_context", q


def test_heading_scoped_chunks_carry_context():
    chunks = chunk_text("# Guide\n\n## Leave\nLeave is 24 days.\n\n## Pay\nPay is monthly.")
    assert len(chunks) == 2
    assert chunks[0].startswith("Guide > Leave.")
    assert "Pay is monthly" not in chunks[0]


def test_answer_never_empty_and_sources_are_cited_only():
    store = make_store()
    result = ask(store, "How long is the trial period for new joiners?")
    assert result["answer"].strip()
    assert "three months" in result["answer"]
    from app.answers import cited_numbers
    assert cited_numbers(result["answer"]) == list(
        range(1, len(result["sources"]) + 1))


def test_hard_eval_thresholds():
    store = make_store()
    qa_set = json.loads((SAMPLE_DIR.parent / "evals" / "qa_hard.json").read_text())
    report = evaluate_hard(qa_set, search_store=store)
    assert report["hit_at_3"] == 1.0
    assert report["answer_correct"] >= 0.94
    assert report["no_answer_correct"] == 1.0
    assert report["overall"] >= 0.95


def test_coverage_missing_distinctive_term():
    cov, missing = coverage("How many sick days per year?",
                            "Employees receive 24 days of annual leave per year.")
    assert "sick" in missing and cov < 0.85
