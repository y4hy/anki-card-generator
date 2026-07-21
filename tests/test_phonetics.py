"""Tests for the CMUdict-backed IPA transcription."""

from __future__ import annotations

import pytest

from anki_pipeline.phonetics import phones_to_ipa, to_ipa


@pytest.mark.parametrize(
    "word,expected",
    [
        ("word", "ˈwɝd"),
        ("run", "ˈrʌn"),
        ("don't", "ˈdoʊnt"),
        # Stress mark sits before the onset, and "nd" is not a legal onset,
        # so the primary mark lands before "d" alone.
        ("serendipity", "ˌsɛrənˈdɪpɪti"),
        # "str" IS a legal onset, so the mark goes before the whole cluster.
        ("instruct", "ˌɪnˈstrʌkt"),
        # Unstressed AH reduces to schwa.
        ("photography", "fəˈtɑɡrəfi"),
    ],
)
def test_to_ipa_known_words(word: str, expected: str):
    assert to_ipa(word) == expected


def test_to_ipa_unknown_word_returns_none():
    assert to_ipa("xyzzyqq") is None


def test_to_ipa_multiword_all_tokens_resolve():
    assert to_ipa("excuse me") == "ɪkˈskjus ˈmi"


def test_to_ipa_multiword_returns_none_if_any_token_unknown():
    """A partial transcription is worse than none — the learner can't tell."""
    assert to_ipa("kusura bakma") is None
    assert to_ipa("excuse zzzqqq") is None


def test_to_ipa_empty():
    assert to_ipa("") is None
    assert to_ipa("   ") is None


def test_unstressed_ah_and_er_reduce():
    # AH0 -> schwa, AH1 -> wedge
    assert phones_to_ipa(["AH0"]) == "ə"
    assert phones_to_ipa(["AH1"]) == "ˈʌ"
    # ER0 -> r-coloured schwa, ER1 -> stressed variant
    assert phones_to_ipa(["ER0"]) == "ɚ"
    assert phones_to_ipa(["ER1"]) == "ˈɝ"


def test_primary_stress_wins_over_secondary_at_same_position():
    """Two marks can resolve to one index; primary must not be overwritten."""
    ipa = phones_to_ipa(["B", "AA1", "B"])
    assert ipa.count("ˈ") == 1
    assert ipa.startswith("ˈ")
