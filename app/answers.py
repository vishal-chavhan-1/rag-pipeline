"""Grounded answer generation with citations.

Default (zero API keys): extractive answering — the best sentences are
lifted verbatim from the retrieved chunks and cited as [1], [2], ...
so every claim is traceable to a source chunk. If retrieval finds
nothing relevant, the answer is an explicit "insufficient context"
instead of a hallucination.

Optional: set OPENAI_API_KEY to generate with an OpenAI chat model
(GPT-4o / GPT-4o-mini) over the same numbered context, with the same
citation contract. Any LLM failure falls back to extractive mode.
"""
import os
import re

import httpx

from .chunking import split_sentences
from .store import SearchHit
from .textutil import content_tokens

INSUFFICIENT = ("I don't have enough relevant context in the indexed "
                "documents to answer that. Try ingesting a document "
                "that covers this topic, or rephrase the question.")

# A hit must clear this bar (final blended score) and share at least
# one content word with the question to count as relevant context.
MIN_SCORE = 0.18


def relevant_hits(question: str, hits: list[SearchHit]) -> list[SearchHit]:
    q_tokens = set(content_tokens(question))
    kept = []
    for hit in hits:
        overlap = q_tokens & set(content_tokens(hit.chunk.text))
        if hit.score >= MIN_SCORE and overlap:
            kept.append(hit)
    return kept


def _extractive_answer(question: str, hits: list[SearchHit],
                       max_sentences: int = 4) -> str:
    q_tokens = set(content_tokens(question))
    scored: list[tuple[float, int, str]] = []
    for n, hit in enumerate(hits, start=1):
        for sentence in split_sentences(hit.chunk.text):
            s_tokens = set(content_tokens(sentence))
            if not s_tokens:
                continue
            overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            if overlap > 0:
                scored.append((overlap + hit.score * 0.1, n, sentence.strip()))
    if not scored:
        return INSUFFICIENT
    scored.sort(key=lambda x: x[0], reverse=True)
    # Keep only sentences with meaningful query overlap — weak matches
    # from lower-ranked chunks add noise, not grounding.
    # Never filter out every sentence: a paraphrased question can score
    # below 0.3 on its best sentence, which used to yield an empty answer.
    cutoff = min(max(0.3, scored[0][0] * 0.5), scored[0][0])
    scored = [s for s in scored if s[0] >= cutoff]
    picked, seen = [], set()
    for _, n, sentence in scored:
        key = sentence.lower()[:80]
        if key in seen:
            continue
        seen.add(key)
        picked.append(f"{sentence} [{n}]")
        if len(picked) >= max_sentences:
            break
    return " ".join(picked)


def _openai_answer(question: str, hits: list[SearchHit]) -> str:
    context = "\n\n".join(
        f"[{n}] ({hit.chunk.doc_name}) {hit.chunk.text}"
        for n, hit in enumerate(hits, start=1))
    resp = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        json={
            "model": os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            "messages": [
                {"role": "system",
                 "content": "Answer ONLY from the numbered context. Cite every "
                            "claim with [n] matching the context number. If the "
                            "context does not contain the answer, say so plainly."},
                {"role": "user",
                 "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            "temperature": 0,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def answer_question(question: str, hits: list[SearchHit]) -> dict:
    """Return {answer, mode, sources[]} with 1-based citation numbers."""
    kept = relevant_hits(question, hits)
    sources = [{
        "citation": n,
        "chunk_id": hit.chunk.chunk_id,
        "doc_name": hit.chunk.doc_name,
        "score": hit.score,
        "dense_score": hit.dense_score,
        "bm25_score": hit.bm25_score,
        "text": hit.chunk.text,
    } for n, hit in enumerate(kept, start=1)]

    if not kept:
        return {"answer": INSUFFICIENT, "mode": "insufficient_context",
                "sources": []}

    if os.getenv("OPENAI_API_KEY") and os.getenv("ANSWER_MODE", "auto") != "extractive":
        try:
            answer = _openai_answer(question, kept)
            cited = cited_numbers(answer)
            if cited and max(cited) <= len(sources):
                return {"answer": answer, "mode": "openai", "sources": sources}
            # Uncited or out-of-range citations: do not trust it.
        except Exception:
            pass  # fall through to extractive — never fail the request
    answer = _extractive_answer(question, kept)
    if answer == INSUFFICIENT:
        return {"answer": answer, "mode": "insufficient_context", "sources": []}
    return {"answer": answer, "mode": "extractive", "sources": sources}


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
