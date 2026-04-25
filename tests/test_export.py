"""Tests for the export stage — actually writes a .apkg and verifies it."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path

from anki_pipeline import db
from anki_pipeline.export import export


def _seed_card(conn, canonical: str, payload: dict) -> None:
    cur = conn.execute(
        "INSERT INTO lemmas (canonical, source_language) VALUES (?, ?)",
        (canonical, "en"),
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


def test_export_html_escapes_user_content(tmp_path: Path):
    """Make sure example sentences with HTML special chars don't break templates."""
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_card(
        conn,
        "less",
        {
            "definition": "smaller in amount",
            "meanings": [
                {"sense": "adj", "example": "5 < 10 means 5 is less than 10."}
            ],
        },
    )

    out = tmp_path / "deck.apkg"
    counts = export(conn, out)
    assert counts["cards_added"] == 1

    # Open the inner sqlite and verify the field contains escaped HTML
    with zipfile.ZipFile(out) as zf:
        zf.extractall(tmp_path / "extracted")
    inner_db = next((tmp_path / "extracted").glob("collection.anki*"))
    inner = sqlite3.connect(inner_db)
    flds = [r[0] for r in inner.execute("SELECT flds FROM notes").fetchall()]
    assert any("&lt;" in f and "&gt;" in f for f in flds)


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
