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
from .textutil import content_tokens, coverage, normalize_tokens

def openai_chat_url():
    """Chat-completions URL for any OpenAI-compatible provider.

    OPENAI_BASE_URL defaults to https://api.openai.com/v1; point it at
    a free provider instead, e.g. https://text.pollinations.ai (no
    signup), https://api.groq.com/openai/v1, or
    https://openrouter.ai/api/v1. Pollinations serves its
    OpenAI-compatible route under /openai, so its bare host is
    normalised here.
    """
    base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if "pollinations.ai" in base and base.split("pollinations.ai", 1)[1] in ("", "/"):
        base += "/openai"
    return f"{base}/chat/completions"


def openai_headers():
    """Auth header, or none for keyless providers.

    OPENAI_API_KEY=free (or none/anonymous) means "send no
    Authorization header" — Pollinations accepts a placeholder key,
    but OVHcloud/Kilo anonymous lanes reject any key at all.
    """
    key = os.getenv("OPENAI_API_KEY", "")
    if key.strip().lower() in ("", "free", "none", "anonymous"):
        return {}
    return {"Authorization": f"Bearer {key}"}


INSUFFICIENT = ("I don't have enough relevant context in the indexed "
                "documents to answer that. Try ingesting a document "
                "that covers this topic, or rephrase the question.")

GREETING = (
    "Hello! 👋 I'm a RAG demo — I answer questions from the indexed "
    "documents using hybrid search (BM25 + embeddings), with citations "
    "for every claim, and I say so when the documents don't cover "
    "something instead of making it up.\n\nTry asking:\n"
    "• How many days of annual leave do employees get?\n"
    "• What does the Nimbus Notes Pro plan cost?\n"
    "• Can we deploy manually on a Friday afternoon?")

_GREETING_RE = re.compile(
    r"^(hello+|hi+|hey+|namaste|namaskar|hola|yo|greetings|"
    r"good (morning|afternoon|evening|day))"
    r"( there| friend| friends| everyone| team| all)?"
    r"( how are you| how is it going| whats up| what s up)?$|"
    r"^(how are you|how is it going|whats up|what s up|"
    r"thanks|thank you|thankyou|bye|goodbye|ok|okay|cool|nice|great)$")
_HELP_RE = re.compile(
    r"^(who are you|what are you|what can you do|what do you do|"
    r"help|help me|what is this|what is this demo|how does this work|"
    r"how do you work|what can i ask|what should i ask|"
    r"sample questions|example questions|examples|show examples|"
    r"what documents (do you have|are indexed)|which documents.*)$")


def smalltalk_response(question: str) -> dict | None:
    """Friendly reply for greetings/help, else None (real question).

    Only short, whole-message matches count, so "hello, how many leave
    days?" still goes through retrieval and no-answer refusal is
    unchanged for real questions the documents don't cover.
    """
    norm = re.sub(r"[^a-z0-9 ]+", " ", question.lower())
    norm = " ".join(norm.split())
    if len(norm.split()) > 8:
        return None
    if _GREETING_RE.match(norm):
        return {"answer": GREETING, "mode": "greeting", "sources": []}
    if _HELP_RE.match(norm):
        return {"answer": GREETING, "mode": "help", "sources": []}
    return None


_LEADING_GREETING_RE = re.compile(
    r"^\s*(hello+|hi+|hey+|namaste|namaskar|hola|"
    r"good (morning|afternoon|evening|day))\b[\s,!.:;-]*", re.I)


def strip_leading_greeting(question: str) -> str:
    """Drop a greeting prefix ("Hello, how many...?") so the greeting
    word doesn't count as a missing distinctive term in coverage."""
    stripped = _LEADING_GREETING_RE.sub("", question, count=1).strip()
    return stripped if len(stripped.split()) >= 3 else question

# A hit must clear this bar (final blended score) and actually cover
# some of the question's content stems (stem/synonym/fuzzy aware).
MIN_SCORE = 0.18
# Calibrated on evals/qa_hard.json: answerable questions cover >=~0.55
# of their content stems in the top-3 chunks with no distinctive term
# missing; near-miss no-answer questions (maternity leave, sick days,
# student discount...) leave a distinctive term unmatched. If such a
# term is missing and coverage is not overwhelming, say so instead of
# answering a different question from a related chunk.
MIN_COVERAGE = 0.40
STRONG_COVERAGE = 0.85


def relevant_hits(question: str, hits: list[SearchHit]) -> list[SearchHit]:
    kept = []
    for hit in hits:
        cov, _ = coverage(question, hit.chunk.text)
        if hit.score >= MIN_SCORE and cov >= 0.15:
            kept.append(hit)
    return kept


def _answerable(question: str, hits: list[SearchHit]) -> bool:
    if not hits:
        return False
    union = " ".join(h.chunk.text for h in hits[:5])
    cov, missing = coverage(question, union)
    if cov < MIN_COVERAGE:
        return False
    distinctive = [m for m in missing if len(m) >= 3]
    return not distinctive or cov >= STRONG_COVERAGE


_HEADING_RE = re.compile(r"^[^.!?]{0,80}>[^.!?]{0,80}\.$")
_NUMBER_Q = re.compile(r"\b(how (many|much|long|often|fast|quickly|far)|"
                       r"when|within|price|cost|limit|maximum|minimum)\b", re.I)


def _extractive_answer(question: str, hits: list[SearchHit],
                       max_sentences: int = 4) -> str:
    wants_number = bool(_NUMBER_Q.search(question))
    scored: list[tuple[float, int, str]] = []
    for n, hit in enumerate(hits, start=1):
        for sentence in split_sentences(hit.chunk.text):
            sentence = sentence.strip()
            # Skip heading-context fragments ("Company Handbook >
            # Leave policy.") — they are labels, not answers.
            if len(sentence) < 25 or _HEADING_RE.match(sentence):
                continue
            cov, _ = coverage(question, sentence)
            if cov <= 0:
                continue
            score = cov + hit.score * 0.15
            if re.search(r"\bformat\b", question, re.I) and re.search(
                    r"\b(markdown|pdf|csv|json|zip|docx?|xlsx?|html|xml|"
                    r"as [A-Z][a-z]+ files?)\b", sentence):
                score += 0.25
            if wants_number and re.search(r"\d|\b(one|two|three|four|five|"
                                          r"six|ten|fourteen|thirty|ninety)\b",
                                          sentence, re.I):
                score += 0.18
            scored.append((score, n, sentence))
    if not scored:
        return INSUFFICIENT
    scored.sort(key=lambda x: x[0], reverse=True)
    # Relative cutoff only: an absolute floor used to filter out every
    # sentence for paraphrased questions, yielding an empty answer.
    cutoff = scored[0][0] * 0.65
    picked, seen = [], set()
    for score, n, sentence in scored:
        if score < cutoff and picked:
            continue
        key = " ".join(normalize_tokens(sentence)[:8])
        if key in seen:
            continue
        seen.add(key)
        picked.append(f"{sentence} [{n}]")
        if len(picked) >= max_sentences:
            break
    return " ".join(picked) if picked else INSUFFICIENT


def _openai_answer(question: str, hits: list[SearchHit]) -> str:
    context = "\n\n".join(
        f"[{n}] ({hit.chunk.doc_name}) {hit.chunk.text}"
        for n, hit in enumerate(hits, start=1))
    resp = httpx.post(
        openai_chat_url(),
        headers=openai_headers(),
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
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def answer_question(question: str, hits: list[SearchHit]) -> dict:
    """Return {answer, mode, sources[]} with 1-based citation numbers."""
    smalltalk = smalltalk_response(question)
    if smalltalk:
        return smalltalk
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

    if not kept or not _answerable(question, kept):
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
    # Citation precision: return only sources actually cited, renumbered
    # in citation order, so the source list never pads with unused chunks.
    cited = []
    for n in cited_numbers(answer):
        if n not in cited and 1 <= n <= len(sources):
            cited.append(n)
    if cited:
        remap = {old: i + 1 for i, old in enumerate(cited)}
        answer = re.sub(r"\[(\d+)\]",
                        lambda m: f"[{remap.get(int(m.group(1)), m.group(1))}]",
                        answer)
        sources = [{**sources[old - 1], "citation": remap[old]}
                   for old in cited]
    return {"answer": answer, "mode": "extractive", "sources": sources}


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
