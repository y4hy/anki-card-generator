"""Deterministic cleaning rules applied at ingest, before any LLM call.

The pipeline used to hand every raw row to the LLM and let it flag junk. That
works, but a sentence someone pasted into their dictionary app costs exactly as
much as a real headword. These rules catch the obvious cases locally so they
never reach `normalize`.

Rejected rows are still inserted into `raw_terms` (with `skipped = 1` and a
`skip_reason`) rather than dropped, so the decision stays auditable and ingest
stays idempotent.
"""

from __future__ import annotations

import re

# Longest thing we'd plausibly look up. "cut somebody some slack" is 23 chars.
MAX_LENGTH = 60

# Token counts above which an entry reads as prose rather than a lookup.
# Real lookups are overwhelmingly 1-4 tokens ("cut somebody some slack" is 4);
# 5+ is almost always a pasted sentence. Note `normalize_raw` has already
# stripped the trailing period by the time these apply, so token count — not
# punctuation — has to carry the sentence check. The tradeoff is that long
# idioms ("kill two birds with one stone") get skipped; that's rare enough to
# accept in exchange for catching every 5-word sentence.
MAX_TOKENS = 5
SENTENCE_TOKENS = 4

_WHITESPACE = re.compile(r"\s+")
# Wrapping quotes/brackets people paste along with the word, as (open, close)
# pairs. Only a *matched* pair is stripped — a bare `str.strip()` over these
# characters would turn "sowwie (sorry)" into "sowwie (sorry", eating the
# closing paren of a legitimate interior gloss.
_WRAPPER_PAIRS = {
    '"': '"',
    "“": "”",
    "'": "'",
    "‘": "’",
    "(": ")",
    "[": "]",
    "{": "}",
    "<": ">",
    "*": "*",
    "_": "_",
    "`": "`",
}
_TRAILING_PUNCT = ".,;:!?…"

_URL_OR_EMAIL = re.compile(
    r"""(
        https?://          # explicit scheme
      | www\.              # bare www
      | \S+@\S+\.\S+       # email
      | ^@\w+$             # @handle
      | \b\S+\.(com|org|net|io|dev|co\.uk)\b
    )""",
    re.VERBOSE | re.IGNORECASE,
)

_SENTENCE_END = re.compile(r"[.!?…]")
_HAS_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


def normalize_raw(text: str) -> str:
    """Collapse whitespace and strip wrapping/trailing punctuation.

    Deliberately conservative: it does not lowercase (normalize's LLM step owns
    canonicalisation) and does not touch interior punctuation, so "sowwie
    (sorry)" survives intact for the LLM to resolve.
    """
    text = _WHITESPACE.sub(" ", text).strip()
    # Peel matched wrapper pairs one layer at a time — pasted text often
    # carries several ('"(word)"').
    while len(text) >= 2 and _WRAPPER_PAIRS.get(text[0]) == text[-1]:
        text = text[1:-1].strip()
    return text.rstrip(_TRAILING_PUNCT).strip()


def classify(text: str) -> str | None:
    """Return a `skip_reason` for unusable entries, or None to keep.

    Order matters: the cheapest and most specific checks run first so the
    reported reason is the most informative one.
    """
    if not text:
        return "empty"

    if not _HAS_LETTER.search(text):
        # Pure digits, punctuation, or emoji — nothing to define.
        return "no_letters"

    if len(text) == 1:
        return "single_char"

    if _URL_OR_EMAIL.search(text):
        return "url_or_email"

    if len(text) > MAX_LENGTH:
        return "too_long"

    tokens = text.split()
    n = len(tokens)
    terminators = len(_SENTENCE_END.findall(text))

    # A lookup is a word or a short phrase. Prose has more tokens, internal
    # sentence punctuation, or comma-separated clauses.
    if (
        n >= MAX_TOKENS
        or terminators >= 2
        or (n >= SENTENCE_TOKENS and terminators >= 1)
        or (n >= SENTENCE_TOKENS and "," in text)
    ):
        return "sentence_like"

    return None
