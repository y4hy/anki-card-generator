"""Tests for the generate stage."""

from __future__ import annotations

import json
from pathlib import Path

from anki_pipeline import db
from anki_pipeline.generate import generate
from anki_pipeline.ollama_client import OllamaError

from conftest import FakeOllamaClient


def _seed_lemmas(conn, canonicals: list[str]) -> None:
    for c in canonicals:
        conn.execute(
            "INSERT INTO lemmas (canonical, source_language) VALUES (?, ?)",
            (c, "en"),
        )
    conn.commit()


def test_generate_creates_card_per_lemma(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_lemmas(conn, ["empath", "tablecloth"])

    def responder(prompt: str, system):
        # Echo a valid card payload using the word from the prompt
        if "empath" in prompt:
            return {
                "definition": "a person highly attuned to others' feelings",
                "meanings": [
                    {"sense": "noun: empathic person", "example": "She is a true empath."}
                ],
            }
        return {
            "definition": "a cloth covering a table",
            "meanings": [
                {"sense": "noun", "example": "He laid a tablecloth on the dinner table."}
            ],
        }

    fake = FakeOllamaClient(responder=responder)
    counts = generate(conn, fake)
    assert counts["generated"] == 2
    assert counts["failed"] == 0

    cards = conn.execute("SELECT lemma_id, content_json FROM cards").fetchall()
    assert len(cards) == 2
    payload = json.loads(cards[0]["content_json"])
    assert "definition" in payload
    assert "meanings" in payload


def test_generate_skips_lemmas_with_existing_cards(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_lemmas(conn, ["alpha", "beta"])

    # Pre-create a card for alpha
    alpha_id = conn.execute("SELECT id FROM lemmas WHERE canonical = 'alpha'").fetchone()["id"]
    conn.execute(
        "INSERT INTO cards (lemma_id, content_json, model) VALUES (?, ?, ?)",
        (alpha_id, json.dumps({"definition": "x", "meanings": [{"sense": "s", "example": "e"}]}), "old"),
    )
    conn.commit()

    fake = FakeOllamaClient(
        responses=[
            {"definition": "the second", "meanings": [{"sense": "noun", "example": "Beta test."}]}
        ]
    )
    counts = generate(conn, fake)
    assert counts["generated"] == 1
    # Only beta was processed
    assert len(fake.calls) == 1
    assert "beta" in fake.calls[0]["prompt"].lower()


def test_generate_skips_invalid_payload(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_lemmas(conn, ["alpha", "beta"])

    fake = FakeOllamaClient(
        responses=[
            {"definition": "missing meanings"},  # invalid
            {
                "definition": "ok",
                "meanings": [{"sense": "s", "example": "This is a beta release."}],
            },
        ]
    )
    counts = generate(conn, fake)
    assert counts["generated"] == 1
    assert counts["failed"] == 1


def test_generate_continues_after_ollama_error(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_lemmas(conn, ["alpha", "beta"])

    fake = FakeOllamaClient(
        responses=[
            OllamaError("network down"),
            {
                "definition": "ok",
                "meanings": [{"sense": "s", "example": "This is a beta release."}],
            },
        ]
    )
    counts = generate(conn, fake)
    assert counts["generated"] == 1
    assert counts["failed"] == 1


def test_generate_drops_meanings_whose_example_omits_the_headword(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_lemmas(conn, ["empath"])

    fake = FakeOllamaClient(
        responses=[
            {
                "definition": "a person attuned to others' feelings",
                "meanings": [
                    {"sense": "noun", "example": "She is a true empath."},
                    # Describes the word instead of using it — must be dropped.
                    {"sense": "noun", "example": "It refers to such a person."},
                ],
            }
        ]
    )
    counts = generate(conn, fake)
    assert counts["generated"] == 1
    assert counts["meanings_dropped_no_headword"] == 1

    payload = json.loads(conn.execute("SELECT content_json FROM cards").fetchone()[0])
    assert len(payload["meanings"]) == 1
    assert "empath" in payload["meanings"][0]["example"]
    # The bookkeeping key must not leak into the stored card.
    assert "_dropped" not in payload


def test_generate_fails_when_no_example_uses_the_headword(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_lemmas(conn, ["empath"])

    fake = FakeOllamaClient(
        responses=[
            {
                "definition": "a person attuned to others' feelings",
                "meanings": [{"sense": "noun", "example": "It refers to such a person."}],
            }
        ]
    )
    counts = generate(conn, fake)
    assert counts["generated"] == 0
    assert counts["failed"] == 1
    assert conn.execute("SELECT COUNT(*) FROM cards").fetchone()[0] == 0

    # Attempt recorded so it doesn't retry forever.
    row = conn.execute("SELECT attempts, last_error FROM lemmas").fetchone()
    assert row["attempts"] == 1
    assert "actually used the word" in row["last_error"]


def test_generate_example_match_tolerates_inflection(tmp_path: Path):
    """'run' should match 'running' without needing a stemmer."""
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_lemmas(conn, ["run"])

    fake = FakeOllamaClient(
        responses=[
            {
                "definition": "to move quickly on foot",
                "meanings": [{"sense": "verb", "example": "She was running late."}],
            }
        ]
    )
    assert generate(conn, fake)["generated"] == 1


def test_generate_uses_cmudict_and_skips_asking_for_ipa(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_lemmas(conn, ["word"])

    fake = FakeOllamaClient(
        responses=[
            {
                "definition": "a unit of language",
                "meanings": [{"sense": "noun", "example": "Say the word aloud."}],
            }
        ]
    )
    counts = generate(conn, fake)
    assert counts["phonetic_from_cmudict"] == 1
    assert counts["phonetic_from_llm"] == 0
    # CMUdict covered it, so no tokens were spent asking for IPA.
    assert "ipa" not in fake.calls[0]["system"].lower()

    row = conn.execute("SELECT phonetic, phonetic_source FROM lemmas").fetchone()
    assert row["phonetic"] == "ˈwɝd"
    assert row["phonetic_source"] == "cmudict"


def test_generate_falls_back_to_llm_ipa_when_cmudict_misses(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_lemmas(conn, ["zzzqqq"])

    fake = FakeOllamaClient(
        responses=[
            {
                "definition": "a made-up token",
                "meanings": [{"sense": "noun", "example": "The zzzqqq is fictional."}],
                "ipa": "ˈzɪzkwɪk",
            }
        ]
    )
    counts = generate(conn, fake)
    assert counts["phonetic_from_cmudict"] == 0
    assert counts["phonetic_from_llm"] == 1
    assert "ipa" in fake.calls[0]["system"].lower()

    row = conn.execute("SELECT phonetic, phonetic_source FROM lemmas").fetchone()
    assert row["phonetic"] == "ˈzɪzkwɪk"
    assert row["phonetic_source"] == "llm"

    # The ipa field is stored on the lemma, not duplicated into the card.
    payload = json.loads(conn.execute("SELECT content_json FROM cards").fetchone()[0])
    assert "ipa" not in payload


def test_generate_stores_the_usage_context(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_lemmas(conn, ["accusation"])

    fake = FakeOllamaClient(
        responses=[
            {
                "definition": "a claim that someone has done something wrong",
                "meanings": [
                    {
                        "sense": "noun: a formal charge",
                        "example": "He faced an accusation of fraud at the hearing.",
                        "context": "news and legal writing; 'face an accusation of'",
                    }
                ],
            }
        ]
    )
    assert generate(conn, fake)["generated"] == 1

    payload = json.loads(conn.execute("SELECT content_json FROM cards").fetchone()[0])
    assert payload["meanings"][0]["context"].startswith("news and legal")


def test_generate_tolerates_a_missing_context(tmp_path: Path):
    """A model that omits the note should lose it, not fail the whole lemma."""
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_lemmas(conn, ["empath"])

    fake = FakeOllamaClient(
        responses=[
            {
                "definition": "a person attuned to others' feelings",
                "meanings": [{"sense": "noun", "example": "She is a true empath."}],
            }
        ]
    )
    assert generate(conn, fake)["generated"] == 1

    payload = json.loads(conn.execute("SELECT content_json FROM cards").fetchone()[0])
    assert payload["meanings"][0]["context"] == ""


def test_generate_drops_a_sense_built_on_a_different_word(tmp_path: Path):
    """The guard must reject an example that only looks like the headword.

    This is the 'accusation' -> 'She was accused...' failure: a verb sense on a
    noun headword, previously accepted because the words share a prefix.
    """
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_lemmas(conn, ["accusation"])

    fake = FakeOllamaClient(
        responses=[
            {
                "definition": "a claim that someone has done something wrong",
                "meanings": [
                    {
                        "sense": "noun: a formal charge",
                        "example": "He denied the accusation of theft.",
                    },
                    {
                        "sense": "verb: to charge with wrongdoing",
                        "example": "She was accused of embezzlement in court.",
                    },
                ],
            }
        ]
    )
    counts = generate(conn, fake)
    assert counts["generated"] == 1
    assert counts["meanings_dropped_no_headword"] == 1

    payload = json.loads(conn.execute("SELECT content_json FROM cards").fetchone()[0])
    assert len(payload["meanings"]) == 1
    assert payload["meanings"][0]["sense"].startswith("noun")
