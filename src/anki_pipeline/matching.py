"""Locating a headword inside an example sentence.

Used twice: `generate` rejects examples that don't actually use the word, and
`export` bolds the word where it does appear.
"""

from __future__ import annotations

import re

# Truncation length for inflection-tolerant matching. Four characters lets
# "run" reach "running" and "study" reach "studied" without pulling in a
# stemmer dependency.
STEM_LENGTH = 4


def headword_stems(word: str) -> list[str]:
    """Lowercased prefixes to search for, one per token of the headword."""
    return [token[:STEM_LENGTH] for token in word.lower().split() if token]


def example_uses_headword(example: str, stems: list[str]) -> bool:
    """True when every token of the headword appears in the example."""
    text = example.lower()
    return all(stem in text for stem in stems)


def find_spans(example: str, stems: list[str]) -> list[tuple[int, int]]:
    """Character spans of the whole words matching each stem.

    Returns at most one span per stem (the first occurrence), sorted and
    non-overlapping, so callers can splice markup in without tracking offsets.
    """
    spans: list[tuple[int, int]] = []
    for stem in stems:
        if not stem:
            continue
        # Expand the stem match out to the full surrounding word, so "run"
        # highlights "running" rather than just its first three letters.
        pattern = re.compile(rf"\w*{re.escape(stem)}\w*", re.IGNORECASE)
        for match in pattern.finditer(example):
            span = (match.start(), match.end())
            if not any(s < span[1] and span[0] < e for s, e in spans):
                spans.append(span)
                break
    return sorted(spans)
