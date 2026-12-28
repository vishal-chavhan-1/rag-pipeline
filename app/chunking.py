"""Document chunking with overlap.

Strategy: split by Markdown headings first — each section is chunked
separately and every chunk carries its "Title > Heading" context, so a
fact is never diluted by (or confused with) neighbouring sections.
Within a section, sentences are greedily packed into chunks of
~`chunk_chars`, carrying the last `overlap_chars` into the next chunk
so facts that straddle a boundary stay retrievable.
"""
import re

_SENTENCE_RE = re.compile(r"(?<=[.!?।])\s+|\n{2,}")


def split_sentences(text: str) -> list[str]:
    parts = []
    for block in re.split(r"\n{2,}", text.strip()):
        block = block.strip()
        if not block:
            continue
        # Turn markdown headings into plain sentences so they stay
        # attached to their section but don't swallow the whole block.
        block = re.sub(r"^#{1,6}\s+(.*)$", r"\1.", block, flags=re.MULTILINE)
        block = block.replace("\n", " ")
        parts.extend(s.strip() for s in _SENTENCE_RE.split(block) if s.strip())
    return parts


def _pack(sentences, chunk_chars, overlap_chars):
    chunks, current = [], ""
    for sentence in sentences:
        while len(sentence) > chunk_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.append(sentence[:chunk_chars].strip())
            sentence = sentence[chunk_chars - overlap_chars:]
        if current and len(current) + 1 + len(sentence) > chunk_chars:
            chunks.append(current.strip())
            tail = current[-overlap_chars:] if overlap_chars else ""
            if " " in tail:
                tail = tail.split(" ", 1)[1]
            current = (tail + " " + sentence).strip() if tail else sentence
        else:
            current = (current + " " + sentence).strip() if current else sentence
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]


def _sections(text):
    """[(context_prefix, body)] split on Markdown headings."""
    title, heading, body, sections = "", "", [], []

    def flush():
        text_body = "\n\n".join(body).strip()
        if text_body:
            prefix = " > ".join(x for x in (title, heading) if x)
            sections.append((prefix, text_body))

    for line in (text or "").splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if m:
            flush()
            body = []
            if len(m.group(1)) == 1 and not title:
                title, heading = m.group(2).strip(), ""
            else:
                heading = m.group(2).strip()
        else:
            body.append(line)
    flush()
    return sections


def chunk_text(text: str, chunk_chars: int = 800, overlap_chars: int = 150) -> list[str]:
    """Split `text` into overlapping, heading-scoped chunks."""
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be positive")
    overlap_chars = max(0, min(overlap_chars, chunk_chars // 2))
    sections = _sections(text)
    if not sections:
        return _pack(split_sentences(text), chunk_chars, overlap_chars)
    chunks = []
    for prefix, body in sections:
        # Reserve room for the context prefix inside the size budget.
        budget = max(200, chunk_chars - len(prefix) - 2)
        for piece in _pack(split_sentences(body), budget, overlap_chars):
            chunks.append(f"{prefix}. {piece}" if prefix else piece)
    return chunks
