"""Document chunking with overlap.

Strategy: split into sentences, greedily pack sentences into chunks of
~`chunk_chars`, then carry the last `overlap_chars` of each chunk into
the next one so facts that straddle a boundary stay retrievable.
Markdown headings are kept with the text that follows them.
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


def chunk_text(text: str, chunk_chars: int = 800, overlap_chars: int = 150) -> list[str]:
    """Split `text` into overlapping chunks of roughly `chunk_chars`."""
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be positive")
    overlap_chars = max(0, min(overlap_chars, chunk_chars // 2))
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        # A single very long sentence gets hard-split.
        while len(sentence) > chunk_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.append(sentence[:chunk_chars].strip())
            sentence = sentence[chunk_chars - overlap_chars:]
        if current and len(current) + 1 + len(sentence) > chunk_chars:
            chunks.append(current.strip())
            tail = current[-overlap_chars:] if overlap_chars else ""
            # Start the overlap at a word boundary.
            if " " in tail:
                tail = tail.split(" ", 1)[1]
            current = (tail + " " + sentence).strip() if tail else sentence
        else:
            current = (current + " " + sentence).strip() if current else sentence
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]
