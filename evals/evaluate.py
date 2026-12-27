"""Ragas-style evaluation without the heavy dependency.

Metrics over the labelled QA set (evals/qa_set.json, 34 questions:
one per distinct fact in the 3 sample documents):
  - hit_rate@k / recall@k : expected document appears in top-k hits
  - MRR                   : mean reciprocal rank of the expected doc
  - answer_term_hit       : expected fact terms appear in the answer
  - groundedness          : fraction of answer sentences whose content
                            words substantially overlap a cited source
                            (faithfulness proxy, like Ragas faithfulness)

Run:  python -m evals.evaluate [--k 3]
"""
import argparse
import json
import re
from pathlib import Path

from app.answers import answer_question, cited_numbers
from app.main import store
from app.textutil import content_tokens

QA_PATH = Path(__file__).resolve().parent / "qa_set.json"


def groundedness(answer: str, sources: list[dict]) -> float:
    """Share of cited answer sentences supported by their citation."""
    by_citation = {s["citation"]: s["text"] for s in sources}
    # Citations trail the sentence ("...year. [1] Next...") — pull them
    # inside the sentence boundary before splitting.
    normalised = re.sub(r"([.!?])\s+((?:\[\d+\]\s*)+)", r" \2\1 ", answer)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", normalised) if s.strip()]
    checked = supported = 0
    for sentence in sentences:
        citations = cited_numbers(sentence)
        if not citations:
            continue
        checked += 1
        words = set(content_tokens(re.sub(r"\[\d+\]", "", sentence)))
        if not words:
            continue
        cited_text = " ".join(by_citation.get(c, "") for c in citations)
        overlap = len(words & set(content_tokens(cited_text))) / len(words)
        if overlap >= 0.5:
            supported += 1
    return supported / checked if checked else 0.0


def evaluate(qa_set: list[dict], k: int = 3, search_store=None) -> dict:
    k = max(1, k)
    search_store = search_store or store
    hits_at_k = term_hits = 0
    reciprocal_ranks, grounded_scores = [], []
    rows = []
    for item in qa_set:
        hits = search_store.search(item["question"], top_k=k)
        docs = [h.chunk.doc_name for h in hits]
        rank = docs.index(item["expected_doc"]) + 1 if item["expected_doc"] in docs else 0
        hits_at_k += bool(rank)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        result = answer_question(item["question"], hits)
        term_ok = all(term.lower() in result["answer"].lower()
                      for term in item.get("expected_terms", []))
        term_hits += bool(term_ok)
        g = groundedness(result["answer"], result["sources"])
        grounded_scores.append(g)
        rows.append({"question": item["question"], "expected_doc": item["expected_doc"],
                     "rank": rank, "answer_term_hit": term_ok,
                     "groundedness": round(g, 3)})
    n = max(1, len(qa_set))
    return {
        "questions": len(qa_set), "k": k,
        "hit_rate_at_k": round(hits_at_k / n, 3),
        "recall_at_k": round(hits_at_k / n, 3),  # one relevant doc per question
        "mrr": round(sum(reciprocal_ranks) / n, 3),
        "answer_term_hit_rate": round(term_hits / n, 3),
        "mean_groundedness": round(sum(grounded_scores) / n, 3),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be >= 1")
    qa_set = json.loads(QA_PATH.read_text(encoding="utf-8"))
    report = evaluate(qa_set, k=args.k)
    for row in report.pop("rows"):
        mark = "OK " if row["rank"] else "MISS"
        print(f"[{mark}] rank={row['rank']} grounded={row['groundedness']} "
              f"{row['question']}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
