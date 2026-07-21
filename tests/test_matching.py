"""Tests for headword matching inside example sentences.

The regression cases here come from real cards the pipeline shipped: a prefix
matcher accepted examples that used a *different* word, which in turn let
hallucinated senses through the generate guard.
"""

from __future__ import annotations

import pytest

from anki_pipeline.matching import (
    example_uses_headword,
    find_spans,
    headword_stems,
)


def uses(word: str, example: str) -> bool:
    return example_uses_headword(example, headword_stems(word))


@pytest.mark.parametrize(
    "word,example",
    [
        ("throat", "She cleared her throat before speaking."),
        ("run", "She was running late for the interview."),
        ("study", "He studied all night for the exam."),
        ("study", "She studies medicine in Vienna."),
        ("use", "She used it only once."),
        ("box", "The boxes were stacked against the wall."),
        ("agenda", "The meeting agendas were circulated on Friday."),
        ("commit suicide", "He committed suicide in 1994."),
        ("tamper with", "Someone tampered with the evidence."),
        ("daily", "She reads a daily paper on the train."),
    ],
)
def test_accepts_headword_and_its_inflections(word: str, example: str):
    assert uses(word, example)


@pytest.mark.parametrize(
    "word,example",
    [
        # Shipped on a real card: a hallucinated "strangle" sense of "throat"
        # whose example never contained the word. "thro" was a prefix of
        # "throttle", so the old matcher waved it through.
        ("throat", "The attacker threatened to throttle him."),
        # A verb sense on a noun headword — the example is about "accuse".
        ("accusation", "She was accused of embezzlement in court."),
        ("introduction", "She introduced her friend to the CEO."),
        # Describes the word rather than using it.
        ("empath", "It refers to such a person."),
    ],
)
def test_rejects_merely_similar_words(word: str, example: str):
    assert not uses(word, example)


def test_every_token_of_a_phrase_must_appear():
    assert not uses("tamper with", "Someone tampered the evidence.")


def test_spans_cover_the_whole_inflected_word():
    example = "She was running late."
    assert [example[a:b] for a, b in find_spans(example, headword_stems("run"))] == [
        "running"
    ]


def test_spans_are_returned_for_each_token_of_a_phrase():
    example = "Someone tampered with the evidence."
    spans = find_spans(example, headword_stems("tamper with"))
    assert [example[a:b] for a, b in spans] == ["tampered", "with"]


def test_spans_do_not_overlap_when_tokens_share_a_stem():
    """A repeated token must claim two distinct spans, not the same one twice."""
    example = "Cut somebody some slack, and then cut them some more."
    spans = find_spans(example, headword_stems("cut cut"))
    assert len(spans) == 2
    assert spans[0][1] <= spans[1][0]


def test_no_spans_when_the_word_is_absent():
    assert find_spans("It refers to such a person.", headword_stems("empath")) == []
