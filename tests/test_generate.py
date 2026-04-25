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
            {"definition": "ok", "meanings": [{"sense": "s", "example": "e"}]},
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
            {"definition": "ok", "meanings": [{"sense": "s", "example": "e"}]},
        ]
    )
    counts = generate(conn, fake)
    assert counts["generated"] == 1
    assert counts["failed"] == 1
