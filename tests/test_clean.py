"""Tests for the deterministic ingest-time cleaning rules."""

from __future__ import annotations

import pytest

from anki_pipeline.clean import classify, normalize_raw


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("  hello   world  ", "hello world"),
        ('"quoted"', "quoted"),
        ("“smart quotes”", "smart quotes"),
        ("(parens)", "parens"),
        ("**bold**", "bold"),
        ("word.", "word"),
        ("word...", "word"),
        ("word!?", "word"),
        # Interior punctuation is preserved — the LLM resolves these.
        ("sowwie (sorry)", "sowwie (sorry)"),
        ("don't", "don't"),
        # Layered wrappers get peeled.
        ('"(word)"', "word"),
    ],
)
def test_normalize_raw(raw: str, expected: str):
    assert normalize_raw(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "empath",
        "archaic",
        "kusura bakma",
        "excuse me",
        "sowwie (sorry)",
        "cut somebody some slack",
        "a piece of cake",
        "don't",
        "well-being",
        "naïve",
    ],
)
def test_classify_keeps_real_lookups(text: str):
    assert classify(text) is None


@pytest.mark.parametrize(
    "text,reason",
    [
        ("", "empty"),
        ("123", "no_letters"),
        ("!!!", "no_letters"),
        ("🙂", "no_letters"),
        ("a", "single_char"),
        ("https://example.com/page", "url_or_email"),
        ("www.example.com", "url_or_email"),
        ("someone@example.com", "url_or_email"),
        ("@handle", "url_or_email"),
        ("a" * 61, "too_long"),
        # Prose: 5+ tokens, even with the trailing period already stripped.
        ("I went to the store", "sentence_like"),
        ("this is a full sentence that got pasted", "sentence_like"),
        # 4 tokens rescued by interior sentence punctuation.
        ("Hello. How are you", "sentence_like"),
        # 4 tokens rescued by a comma.
        ("well, that is odd", "sentence_like"),
    ],
)
def test_classify_rejects(text: str, reason: str):
    assert classify(text) == reason


def test_classify_runs_on_normalized_text():
    """The two functions compose: a trailing period must not survive to classify."""
    assert classify(normalize_raw("  serendipity.  ")) is None
