"""Tests for the ingest stage."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from anki_pipeline import db
from anki_pipeline.ingest import ingest


def _make_xlsx(tmp_path: Path, terms: list[str]) -> Path:
    p = tmp_path / "history.xlsx"
    pd.DataFrame({"Terms": terms}).to_excel(p, index=False)
    return p


def test_ingest_basic(tmp_path: Path):
    src = _make_xlsx(tmp_path, ["empath", "sermek", "tablecloth"])
    conn = db.connect(tmp_path / "test.db")
    db.init_schema(conn)

    counts = ingest(conn, src)
    assert counts["inserted"] == 3
    assert counts["skipped_duplicate"] == 0

    rows = conn.execute("SELECT raw_text FROM raw_terms ORDER BY row_index").fetchall()
    assert [r["raw_text"] for r in rows] == ["empath", "sermek", "tablecloth"]


def test_ingest_skips_empty_and_whitespace(tmp_path: Path):
    src = _make_xlsx(tmp_path, ["word", "", "  ", "another"])
    conn = db.connect(tmp_path / "test.db")
    db.init_schema(conn)

    counts = ingest(conn, src)
    # Empty and whitespace-only rows dropped
    assert counts["inserted"] == 2


def test_ingest_is_idempotent(tmp_path: Path):
    src = _make_xlsx(tmp_path, ["alpha", "beta", "gamma"])
    conn = db.connect(tmp_path / "test.db")
    db.init_schema(conn)

    ingest(conn, src)
    counts = ingest(conn, src)
    # Second run inserts nothing
    assert counts["inserted"] == 0
    assert counts["skipped_duplicate"] == 3
    assert conn.execute("SELECT COUNT(*) FROM raw_terms").fetchone()[0] == 3


def test_ingest_appends_new_rows_on_larger_export(tmp_path: Path):
    src1 = _make_xlsx(tmp_path / "a", ["alpha", "beta"])
    src1.parent.mkdir(exist_ok=True)
    src1 = _make_xlsx(tmp_path, ["alpha", "beta"])
    conn = db.connect(tmp_path / "test.db")
    db.init_schema(conn)
    ingest(conn, src1)

    # Larger export (same source name): existing rows skipped, new ones added
    src2 = _make_xlsx(tmp_path, ["alpha", "beta", "gamma"])
    counts = ingest(conn, src2)
    assert counts["inserted"] == 1
    assert counts["skipped_duplicate"] == 2
