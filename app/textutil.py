"""Shared text helpers: tokenisation and stopwords.

Tokenisation is Unicode-aware: letters, numbers and combining marks
in any script (Latin, Devanagari/Hindi, accented text, ...) form
tokens, so non-English documents are searchable too. An ASCII-only
regex would silently drop e.g. Hindi text from every index.
"""
import unicodedata

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "and",
    "or", "but", "if", "then", "than", "so", "such", "as", "it", "its",
    "this", "that", "these", "those", "i", "you", "he", "she", "we",
    "they", "my", "your", "our", "their", "what", "which", "who", "whom",
    "when", "where", "why", "how", "do", "does", "did", "can", "could",
    "should", "would", "will", "shall", "may", "might", "must", "have",
    "has", "had", "not", "no", "yes", "about", "into", "over", "under",
    "per", "via",
}


def _is_token_char(ch: str) -> bool:
    # Letters, numbers and combining marks (Devanagari vowel signs,
    # accents) belong inside a token; punctuation/space/underscore split.
    return unicodedata.category(ch)[0] in "LNM"


def tokenize(text: str, drop_stopwords: bool = False) -> list[str]:
    tokens, current = [], []
    for ch in (text or "").lower():
        if _is_token_char(ch):
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def content_tokens(text: str) -> list[str]:
    """Tokens with stopwords removed — used for relevance checks."""
    return tokenize(text, drop_stopwords=True)

# --- Normalisation for retrieval (stemming-lite, synonyms, typos) ----
# Exact-token matching misses "requests" vs "request", "vacation" vs
# "leave", and one-letter typos. The helpers below give every retrieval
# stage (BM25, embeddings, rerank, answer selection) the same forgiving
# view of a token, without any external dependency.

_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "fourteen": "14",
    "fifteen": "15", "twenty": "20", "thirty": "30", "ninety": "90",
}
_NUMBER_DIGITS = {v: k for k, v in _NUMBER_WORDS.items()}

# Bidirectional synonym groups (canonical forms are stemmed below).
_SYNONYM_GROUPS = [
    {"leave", "vacation", "holiday", "timeoff", "pto"},
    {"remote", "wfh", "remotely"},
    {"cost", "price", "pricing", "charge", "fee", "rupees", "inr"},
    {"download", "export"},
    {"probation", "trial"},
    {"incident", "outage", "downtime"},
    {"quickly", "fast", "soon", "rapidly"},
    {"request", "apply", "submit"},
    {"employee", "staff", "worker"},
    {"refund", "reimburse", "reimbursement", "repayment"},
    {"password", "passwd", "credential"},
    {"merge", "merging"},
    {"approve", "approval", "approving", "review"},
    {"carry", "rollover", "forward"},
    {"device", "devices"},
    {"joining", "joiner", "onboarding"},
    {"acknowledge", "respond", "response"},
    {"maximum", "max", "limit", "cap", "capped"},
    {"minimum", "min", "least"},
    {"frequently", "often", "frequency"},
    {"format", "filetype"},
    {"ahead", "advance", "before"},
    {"money", "cash", "payment"},
    {"buy", "purchase", "subscription", "plan"},
    {"help", "support"},
    {"photo", "picture", "image"},
    {"salary", "pay", "compensation", "ctc"},
    {"job", "role", "position", "opening"},
    {"big", "large", "size"},
    {"encryption", "encrypted", "encrypt"},
    {"kept", "keep", "retain", "retained"},
    {"taken", "take", "backups", "backup"},
    {"pr", "pull"},
    {"roll", "carry", "rollover"},
    {"written", "write", "writes"},
    {"keep", "retain", "retained", "retention", "store", "stored"},
]


def stem(token: str) -> str:
    """Very small suffix stemmer (English-ish, safe on other scripts:
    non-ASCII tokens are returned unchanged)."""
    t = token.lower()
    if len(t) <= 3 or not t.isascii() or t.isdigit():
        return t
    if t.endswith("ly") and len(t) > 5:
        t = t[:-2]  # monthly->month, quickly->quick, frequently->frequent
    for suffix, repl in (("ees", "ee"), ("ies", "y"), ("tion", "t"), ("ing", ""), ("edly", ""),
                         ("ed", ""), ("es", ""), ("s", "")):
        if t.endswith(suffix) and len(t) - len(suffix) >= 3:
            t = t[: -len(suffix)] + repl
            break
    # undouble a final consonant left by -ing/-ed ("stopped" -> "stop")
    if len(t) >= 4 and t[-1] == t[-2] and t[-1] not in "aeiou":
        t = t[:-1]
    if t.endswith("e") and len(t) > 4:
        t = t[:-1]
    if t.endswith("y") and len(t) > 4:
        t = t[:-1] + "i"  # carry/carried, policy/policies converge
    return t


def _build_synonyms() -> dict[str, set[str]]:
    table: dict[str, set[str]] = {}
    for group in _SYNONYM_GROUPS:
        stemmed = {stem(w) for w in group}
        for word in stemmed:
            table.setdefault(word, set()).update(stemmed - {word})
    for word, digit in _NUMBER_WORDS.items():
        table.setdefault(word, set()).add(digit)
        table.setdefault(digit, set()).add(word)
    return table


SYNONYMS = _build_synonyms()


def normalize_tokens(text: str, drop_stopwords: bool = True) -> list[str]:
    """Stemmed content tokens — the shared retrieval vocabulary."""
    toks = tokenize(text, drop_stopwords=drop_stopwords)
    return [stem(t) for t in toks]


def expand_tokens(tokens) -> dict[str, float]:
    """Query expansion: original stems weight 1.0, synonyms 0.55,
    number-word/digit equivalents 0.8. Returns {stem: weight}."""
    weights: dict[str, float] = {}
    for extra in phrase_stems([stem(t) for t in tokens]):
        weights[extra] = max(weights.get(extra, 0.0), 0.8)
    for token in tokens:
        s = stem(token)
        weights[s] = max(weights.get(s, 0.0), 1.0)
        for syn in SYNONYMS.get(s, ()):
            w = 0.8 if syn.isdigit() or s.isdigit() else 0.55
            weights[syn] = max(weights.get(syn, 0.0), w)
    return weights


def _edit_distance_le1(a: str, b: str) -> bool:
    """True if a and b differ by at most one insert/delete/substitute
    (or one adjacent transposition) — cheap typo tolerance."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        return (len(diffs) == 2 and diffs[1] == diffs[0] + 1
                and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]])
    if la > lb:
        a, b, la, lb = b, a, lb, la
    i = j = edits = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            edits += 1
            j += 1
            if edits > 1:
                return False
    return True


def token_matches(query_stem: str, doc_stems: set[str]) -> float:
    """Best match quality of one query stem against a doc's stems:
    1.0 exact, 0.55 synonym, 0.7 one-typo fuzzy (len>=5), else 0."""
    if query_stem in doc_stems:
        return 1.0
    if SYNONYMS.get(query_stem, set()) & doc_stems:
        return 0.55
    if len(query_stem) >= 5 and query_stem.isalpha():
        for cand in doc_stems:
            if (abs(len(cand) - len(query_stem)) <= 1 and cand.isalpha()
                    and _edit_distance_le1(query_stem, cand)):
                return 0.7
    return 0.0


def coverage(query_text: str, doc_text: str) -> tuple[float, list[str]]:
    """Weighted fraction of query content stems matched in doc_text,
    plus the unmatched stems. Generic question words count less."""
    generic = {"many", "much", "long", "often", "far", "get", "give",
               "tell", "need", "want", "know", "happen", "thing", "time", "off", "home",
               "each", "back", "new", "all", "format", "length", "size", "recommend",
               "frequent", "fast", "quick", "provid", "requir", "avail", "maximum", "minimum"}
    q_stems = list(dict.fromkeys(normalize_tokens(query_text)))
    q_stems += [e for e in phrase_stems(q_stems) if e not in q_stems]
    if not q_stems:
        return 0.0, []
    doc_stems = set(normalize_tokens(doc_text, drop_stopwords=False))
    total = matched = 0.0
    missing = []
    for s in q_stems:
        w = 0.3 if s in generic else 1.0
        total += w
        quality = token_matches(s, doc_stems)
        matched += w * quality
        if quality == 0 and s not in generic:
            missing.append(s)
    return (matched / total if total else 0.0), missing

_PHRASES = {(stem("time"), stem("off")): stem("leave"),
            (stem("work"), stem("home")): stem("remote"),
            (stem("pull"), stem("request")): stem("merge")}


def phrase_stems(stems: list[str]) -> list[str]:
    """Extra stems implied by multi-word phrases in the query."""
    extra = []
    pairs = set(zip(stems, stems[1:]))
    # "time off" / "work from home" may have stopwords between parts
    as_set = set(stems)
    for (a, b), implied in _PHRASES.items():
        if (a, b) in pairs or (a in as_set and b in as_set):
            extra.append(implied)
    return extra
