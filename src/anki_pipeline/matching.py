"""Locating a headword inside an example sentence.

Used twice: `generate` rejects examples that don't actually use the word, and
`export` bolds the word where it does appear.

Matching is inflection-tolerant but *form-aware*. An earlier version compared
4-character prefixes anywhere in the string, which accepted any word that
merely started the same way: `throat` matched "throttle", `accusation` matched
"accused". Both produced cards whose example never used the headword — and in
the `accusation` case, a verb sense on a noun headword. So instead of
truncating, both sides are reduced to a light stem and compared whole.
"""

from __future__ import annotations

import re

# Word tokens in an example. The apostrophe keeps "don't" and "cat's" intact
# rather than splitting them into fragments that could match by accident.
_WORD_RE = re.compile(r"[A-Za-z']+")

# Inflectional suffixes only, longest first. Derivational ones (-er, -ly, -est)
# are deliberately absent: they strip asymmetrically and do more harm than good
# here. "-er" would reduce the headword "tamper" to "tamp" while the example's
# "tampered" stops at "tamper", turning a correct example into a miss.
# "-ies"/"-ied" are absent too — "-es"/"-ed" plus the i->y repair below handle
# them, where a direct strip would take "studied" all the way to "stud".
_SUFFIXES = ("ing", "es", "ed", "s", "d")

# Consonants that double before a suffix: "run" -> "running", "commit" ->
# "committed". Undoubling is only safe for these.
_DOUBLABLE = set("bdfglmnprtz")


def _stem(word: str) -> str:
    """Reduce a word to a comparison stem.

    Deliberately crude — one suffix strip, then repair the two spelling changes
    English makes when suffixing. Good enough to unify a headword with its
    regular inflections, and short of a real stemmer dependency.
    """
    w = word.lower().strip("'")
    for suffix in _SUFFIXES:
        if len(w) > len(suffix) + 2 and w.endswith(suffix):
            w = w[: -len(suffix)]
            break
    # "running" -> "runn" -> "run"
    if len(w) > 2 and w[-1] == w[-2] and w[-1] in _DOUBLABLE:
        w = w[:-1]
    # "studied" -> "studi" -> "study"
    if len(w) > 2 and w.endswith("i"):
        w = w[:-1] + "y"
    return w


def headword_stems(word: str) -> list[str]:
    """One comparison stem per token of the headword."""
    return [_stem(token) for token in word.lower().split() if token.strip("'")]


def _matches(text_word: str, stem: str) -> bool:
    return _stem(text_word) == stem


def example_uses_headword(example: str, stems: list[str]) -> bool:
    """True when every token of the headword appears in the example.

    Irregular forms ("went" for "go") are not recognised and will read as a
    miss. That is the intended trade: the generate prompt asks for the headword
    in a recognisable form, and a false miss costs one dropped meaning, while a
    false hit ships a card whose example is about a different word.
    """
    words = _WORD_RE.findall(example)
    return all(any(_matches(w, stem) for w in words) for stem in stems)


def find_spans(example: str, stems: list[str]) -> list[tuple[int, int]]:
    """Character spans of the words matching each stem.

    Returns at most one span per stem (the first occurrence), sorted and
    non-overlapping, so callers can splice markup in without tracking offsets.
    """
    spans: list[tuple[int, int]] = []
    for stem in stems:
        if not stem:
            continue
        for match in _WORD_RE.finditer(example):
            span = (match.start(), match.end())
            if not _matches(match.group(), stem):
                continue
            if not any(s < span[1] and span[0] < e for s, e in spans):
                spans.append(span)
                break
    return sorted(spans)
