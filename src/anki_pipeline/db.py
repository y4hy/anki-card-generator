"""SQLite schema and connection management.

The DB is the single source of truth across pipeline stages. Each stage reads
unprocessed rows, calls the LLM, writes back. Stages are idempotent because
they filter on `processed_at IS NULL` (or equivalent).
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_terms (
    id          INTEGER PRIMARY KEY,
    source_file TEXT NOT NULL,
    row_index   INTEGER NOT NULL,
    raw_text    TEXT NOT NULL,
    ingested_at TEXT NOT NULL DEFAULT (datetime('now')),
    lemma_id    INTEGER,
    -- skip flag: set by normalize stage when LLM judges the entry junk
    skipped     INTEGER NOT NULL DEFAULT 0,
    skip_reason TEXT,
    UNIQUE (source_file, row_index, raw_text),
    FOREIGN KEY (lemma_id) REFERENCES lemmas(id)
);

CREATE INDEX IF NOT EXISTS idx_raw_terms_unprocessed
    ON raw_terms (lemma_id, skipped) WHERE lemma_id IS NULL AND skipped = 0;

-- A lemma is the canonical form of a word/phrase. Multiple raw_terms
-- (typos, variants, parenthetical noise) can collapse into one lemma.
CREATE TABLE IF NOT EXISTS lemmas (
    id              INTEGER PRIMARY KEY,
    canonical       TEXT NOT NULL UNIQUE,    -- the normalized headword (English target)
    source_language TEXT,                    -- 'en', 'tr', etc. — language of the original raw term
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS cards (
    id           INTEGER PRIMARY KEY,
    lemma_id     INTEGER NOT NULL UNIQUE,
    -- JSON: {"definition": str, "meanings": [{"sense": str, "example": str}, ...]}
    content_json TEXT NOT NULL,
    model        TEXT NOT NULL,
    generated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (lemma_id) REFERENCES lemmas(id)
);

CREATE TABLE IF NOT EXISTS runs (
    id         INTEGER PRIMARY KEY,
    stage      TEXT NOT NULL,
    model      TEXT,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    ended_at   TEXT,
    status     TEXT NOT NULL DEFAULT 'running',  -- running|ok|error
    counts_json TEXT,
    error_msg  TEXT
);
"""


def connect(db_path: Path | str) -> sqlite3.Connection:
    """Open a connection with sane defaults."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


# Columns added after the initial schema shipped. `SCHEMA` uses
# CREATE TABLE IF NOT EXISTS, so it never alters an existing table — these are
# applied separately against DBs created by an earlier version.
MIGRATIONS: dict[str, dict[str, str]] = {
    "lemmas": {
        "phonetic": "TEXT",
        # 'cmudict' | 'llm' | NULL — lets us tell a free lookup from a paid one.
        "phonetic_source": "TEXT",
        "attempts": "INTEGER NOT NULL DEFAULT 0",
        "last_error": "TEXT",
    },
    "raw_terms": {
        "attempts": "INTEGER NOT NULL DEFAULT 0",
        "last_error": "TEXT",
    },
}


def _migrate(conn: sqlite3.Connection) -> None:
    """Add any columns missing from an existing DB. Safe to run every startup."""
    for table, columns in MIGRATIONS.items():
        existing = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for name, decl in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    conn.commit()


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()
    _migrate(conn)


@contextmanager
def run_record(
    conn: sqlite3.Connection, stage: str, model: str | None = None
) -> Iterator[dict]:
    """Context manager that records a pipeline run in the `runs` table.

    Yields a mutable dict for the stage to populate with counters; on exit
    the row is finalized with status and counts.
    """
    import json

    cur = conn.execute(
        "INSERT INTO runs (stage, model) VALUES (?, ?)", (stage, model)
    )
    run_id = cur.lastrowid
    conn.commit()
    counts: dict = {}
    try:
        yield counts
    except BaseException as exc:
        status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "error"
        conn.execute(
            "UPDATE runs SET ended_at = datetime('now'), status = ?, "
            "error_msg = ?, counts_json = ? WHERE id = ?",
            (status, str(exc), json.dumps(counts), run_id),
        )
        conn.commit()
        raise
    else:
        conn.execute(
            "UPDATE runs SET ended_at = datetime('now'), status = 'ok', "
            "counts_json = ? WHERE id = ?",
            (json.dumps(counts), run_id),
        )
        conn.commit()
