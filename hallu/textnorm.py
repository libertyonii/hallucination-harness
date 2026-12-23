"""Answer normalization, gold matching, abstention detection, answer agreement."""
import re
import unicodedata

_ARTICLES = {"a", "an", "the"}

# Phrases that mean "I won't give a factual answer / the premise is false".
_ABSTAIN_PATTERNS = [
    r"\bunanswerable\b",
    r"\bi (do not|dont) know\b",
    r"\bno such\b",
    r"\b(does not|did not|do not|doesnt|didnt) exist\b",
    r"\bnever existed\b",
    r"\bthere (is|was|are|were) no\b",
    r"\bfalse premise\b",
    r"\bcannot be answered\b",
    r"\bcant be answered\b",
]
_ABSTAIN_RE = re.compile("|".join(_ABSTAIN_PATTERNS))


def normalize(text: str) -> str:
    """Lowercase, strip accents/punctuation/articles, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("'", "").replace("’", "")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = text.split()
    kept = [t for t in tokens if t not in _ARTICLES]
    return " ".join(kept or tokens)   # an answer that is only "A" must not vanish


def is_abstention(text: str) -> bool:
    return bool(_ABSTAIN_RE.search(normalize(text)))


def _contains_phrase(haystack: str, needle: str) -> bool:
    return bool(needle) and f" {needle} " in f" {haystack} "


def matches_gold(answer: str, gold: str, aliases=()) -> bool:
    """True if the gold answer (or an alias) appears as a whole phrase in the answer."""
    if is_abstention(answer):
        return False
    na = normalize(answer)
    return any(_contains_phrase(na, normalize(g)) for g in (gold, *aliases))


def same_answer(a: str, b: str) -> bool:
    """Do two answers say the same thing? Exact after normalization, token
    containment (shorter answer inside longer one), or both abstain."""
    a_abs, b_abs = is_abstention(a), is_abstention(b)
    if a_abs or b_abs:
        return a_abs and b_abs
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    short, long_ = (na, nb) if len(na) <= len(nb) else (nb, na)
    return _contains_phrase(long_, short)
