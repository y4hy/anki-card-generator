"""Tests for the export stage — actually writes a .apkg and verifies it."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path

from anki_pipeline import db
from anki_pipeline.export import export


def _seed_card(conn, canonical: str, payload: dict, phonetic: str | None = None) -> None:
    cur = conn.execute(
        "INSERT INTO lemmas (canonical, source_language, phonetic) VALUES (?, ?, ?)",
        (canonical, "en", phonetic),
    )
    lemma_id = cur.lastrowid
    conn.execute(
        "INSERT INTO cards (lemma_id, content_json, model) VALUES (?, ?, ?)",
        (lemma_id, json.dumps(payload), "test"),
    )
    conn.commit()


def test_export_writes_valid_apkg(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_card(
        conn,
        "empath",
        {
            "definition": "a person attuned to others' feelings",
            "meanings": [
                {"sense": "noun", "example": "She is a true empath."}
            ],
        },
    )
    _seed_card(
        conn,
        "tablecloth",
        {
            "definition": "a cloth for a table",
            "meanings": [
                {"sense": "noun", "example": "Spread the tablecloth."}
            ],
        },
    )

    out = tmp_path / "deck.apkg"
    counts = export(conn, out, deck_name="Test")
    assert counts["cards_added"] == 2
    assert out.exists()
    assert out.stat().st_size > 0

    # An .apkg is a zip with a SQLite db inside; sanity-check that.
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        assert any(n.startswith("collection.anki") for n in names)


def _note_fields(out: Path, tmp_path: Path) -> list[list[str]]:
    """Unzip an .apkg and return each note's fields, split on the 0x1f separator."""
    with zipfile.ZipFile(out) as zf:
        zf.extractall(tmp_path / "extracted")
    inner_db = next((tmp_path / "extracted").glob("collection.anki*"))
    inner = sqlite3.connect(inner_db)
    return [
        r[0].split("\x1f") for r in inner.execute("SELECT flds FROM notes").fetchall()
    ]


def test_export_html_escapes_user_content(tmp_path: Path):
    """Every field must be escaped — not just the example sentence.

    Word and Definition previously went into the note raw, so a headword
    containing markup would render as markup on the card.
    """
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_card(
        conn,
        "<script>less</script>",
        {
            "definition": "smaller in amount <b>than</b> another",
            "meanings": [
                {"sense": "adj", "example": "5 < 10 & 10 > 5 means less."}
            ],
        },
        phonetic="<lɛs>",
    )

    out = tmp_path / "deck.apkg"
    counts = export(conn, out)
    assert counts["cards_added"] == 1

    word, phonetic, definition, meanings = _note_fields(out, tmp_path)[0]

    # No field may contain a raw angle bracket from *user* content.
    assert "<script>" not in word and "&lt;script&gt;" in word
    assert "<" not in phonetic and "&lt;" in phonetic
    assert "<b>" not in definition and "&lt;b&gt;" in definition

    # Meanings is generated markup, so it legitimately contains tags — but the
    # user's characters inside it must still be escaped.
    assert "&lt;" in meanings and "&gt;" in meanings and "&amp;" in meanings
    assert "5 < 10" not in meanings


def test_export_includes_phonetic_field(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_card(
        conn,
        "word",
        {
            "definition": "a unit of language",
            "meanings": [{"sense": "noun", "example": "Say the word aloud."}],
        },
        phonetic="ˈwɝd",
    )

    out = tmp_path / "deck.apkg"
    counts = export(conn, out)
    assert counts["cards_with_phonetic"] == 1

    fields = _note_fields(out, tmp_path)[0]
    assert len(fields) == 4
    assert fields[1] == "ˈwɝd"


def test_export_leaves_phonetic_empty_when_missing(tmp_path: Path):
    """The template's conditional section suppresses the slashes when empty."""
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_card(
        conn,
        "zzzqqq",
        {
            "definition": "a made-up token",
            "meanings": [{"sense": "noun", "example": "The zzzqqq is fictional."}],
        },
    )

    out = tmp_path / "deck.apkg"
    counts = export(conn, out)
    assert counts["cards_with_phonetic"] == 0
    assert _note_fields(out, tmp_path)[0][1] == ""


def test_export_bolds_headword_and_splits_pos(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_card(
        conn,
        "run",
        {
            "definition": "to move quickly on foot",
            "meanings": [
                {"sense": "verb: to move at speed", "example": "She was running late."}
            ],
        },
    )

    out = tmp_path / "deck.apkg"
    export(conn, out)
    meanings = _note_fields(out, tmp_path)[0][3]

    # POS becomes a chip, the rest stays as the sense text.
    assert '<span class="pos">verb</span>' in meanings
    assert '<span class="sense">to move at speed</span>' in meanings
    # Inflected form is bolded in full, not just the matching prefix.
    assert "<b>running</b>" in meanings
    assert '<ol class="meanings">' in meanings


def test_export_skips_bad_json(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)

    cur = conn.execute(
        "INSERT INTO lemmas (canonical, source_language) VALUES ('bad', 'en')"
    )
    lemma_id = cur.lastrowid
    conn.execute(
        "INSERT INTO cards (lemma_id, content_json, model) VALUES (?, ?, ?)",
        (lemma_id, "not json{{{", "test"),
    )
    conn.commit()

    out = tmp_path / "deck.apkg"
    counts = export(conn, out)
    assert counts["cards_added"] == 0
    assert counts["cards_skipped_bad_json"] == 1


def test_export_renders_the_usage_context_note(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_card(
        conn,
        "accusation",
        {
            "definition": "a claim that someone has done something wrong",
            "meanings": [
                {
                    "sense": "noun: a formal charge of wrongdoing",
                    "example": "He faced an accusation of fraud at the hearing.",
                    "context": "common in news and legal writing; usually "
                    "'face' or 'deny' an accusation",
                }
            ],
        },
    )

    out = tmp_path / "deck.apkg"
    export(conn, out)
    _, _, _, meanings = _note_fields(out, tmp_path)[0]

    assert 'class="context"' in meanings
    assert "face&#x27; or &#x27;deny" in meanings or "face' or 'deny" in meanings
    # The example still bolds the headword alongside the new note.
    assert "<b>accusation</b>" in meanings


def test_export_omits_the_context_block_when_absent(tmp_path: Path):
    """Cards written before the context field must render exactly as before."""
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_card(
        conn,
        "empath",
        {
            "definition": "a person attuned to others' feelings",
            "meanings": [{"sense": "noun", "example": "She is a true empath."}],
        },
    )

    out = tmp_path / "deck.apkg"
    export(conn, out)
    _, _, _, meanings = _note_fields(out, tmp_path)[0]

    assert 'class="context"' not in meanings
    assert "<b>empath</b>" in meanings
