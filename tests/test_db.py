"""Tests for schema setup and in-place migration of existing databases."""

from __future__ import annotations

from pathlib import Path

from anki_pipeline import db

# The schema exactly as it shipped before phonetics and attempt tracking were
# added — used to prove an existing pipeline.db survives the upgrade.
OLD_SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_terms (
    id          INTEGER PRIMARY KEY,
    source_file TEXT NOT NULL,
    row_index   INTEGER NOT NULL,
    raw_text    TEXT NOT NULL,
    ingested_at TEXT NOT NULL DEFAULT (datetime('now')),
    lemma_id    INTEGER,
    skipped     INTEGER NOT NULL DEFAULT 0,
    skip_reason TEXT,
    UNIQUE (source_file, row_index, raw_text)
);
CREATE TABLE IF NOT EXISTS lemmas (
    id              INTEGER PRIMARY KEY,
    canonical       TEXT NOT NULL UNIQUE,
    source_language TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS cards (
    id           INTEGER PRIMARY KEY,
    lemma_id     INTEGER NOT NULL UNIQUE,
    content_json TEXT NOT NULL,
    model        TEXT NOT NULL,
    generated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS runs (
    id         INTEGER PRIMARY KEY,
    stage      TEXT NOT NULL,
    model      TEXT,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    ended_at   TEXT,
    status     TEXT NOT NULL DEFAULT 'running',
    counts_json TEXT,
    error_msg  TEXT
);
"""


def _columns(conn, table: str) -> set[str]:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def test_fresh_db_has_all_columns(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    assert {"phonetic", "phonetic_source", "attempts", "last_error"} <= _columns(
        conn, "lemmas"
    )
    assert {"attempts", "last_error"} <= _columns(conn, "raw_terms")


def test_migrates_existing_db_without_losing_data(tmp_path: Path):
    """An existing pipeline.db gains the new columns and keeps its rows."""
    conn = db.connect(tmp_path / "old.db")
    conn.executescript(OLD_SCHEMA)
    conn.execute(
        "INSERT INTO lemmas (canonical, source_language) VALUES ('empath', 'en')"
    )
    conn.execute(
        "INSERT INTO raw_terms (source_file, row_index, raw_text) "
        "VALUES ('h.xlsx', 0, 'empath')"
    )
    conn.commit()

    assert "phonetic" not in _columns(conn, "lemmas")

    db.init_schema(conn)

    assert {"phonetic", "phonetic_source", "attempts", "last_error"} <= _columns(
        conn, "lemmas"
    )
    row = conn.execute("SELECT canonical, phonetic, attempts FROM lemmas").fetchone()
    assert row["canonical"] == "empath"
    assert row["phonetic"] is None
    # NOT NULL DEFAULT 0 backfills existing rows rather than erroring.
    assert row["attempts"] == 0


def test_migration_is_idempotent(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    before = _columns(conn, "lemmas")
    for _ in range(3):
        db.init_schema(conn)
    assert _columns(conn, "lemmas") == before
