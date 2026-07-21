"""Stage 1: ingest the export file into SQLite.

Idempotent: re-running with the same file is a no-op (UNIQUE constraint
on source_file + row_index + raw_text). Re-running with a *larger* export
adds only the new rows.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from pathlib import Path

import pandas as pd

from .clean import classify, normalize_raw
from .db import run_record


def ingest(conn: sqlite3.Connection, source_path: Path) -> dict[str, int]:
    """Load raw terms from an xlsx or csv into the raw_terms table."""
    suffix = source_path.suffix.lower()
    if suffix in {".xlsx", ".xlsm"}:
        df = pd.read_excel(source_path)
    elif suffix == ".csv":
        df = pd.read_csv(source_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    # Heuristic: take the first non-empty column. The export we've seen has
    # a single 'Terms' column, but be lenient.
    col = next((c for c in df.columns if df[c].notna().any()), None)
    if col is None:
        raise ValueError(f"No non-empty columns found in {source_path}")

    terms = df[col].dropna().astype(str).str.strip()
    terms = terms[terms.astype(bool)]  # drop empty strings

    source_name = source_path.name

    with run_record(conn, "ingest") as counts:
        inserted = 0
        skipped_dup = 0
        rejected = Counter()

        # `row_index` is the position in the *source file*, so it must be
        # enumerated over every term — including rejected ones — or a later,
        # larger export would renumber rows and defeat the UNIQUE dedup.
        for idx, raw in enumerate(terms):
            text = normalize_raw(raw)
            reason = classify(text)
            try:
                conn.execute(
                    "INSERT INTO raw_terms "
                    "(source_file, row_index, raw_text, skipped, skip_reason) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (source_name, idx, text, 1 if reason else 0, reason),
                )
            except sqlite3.IntegrityError:
                skipped_dup += 1
                continue
            if reason:
                rejected[reason] += 1
            else:
                inserted += 1

        conn.commit()
        counts["inserted"] = inserted
        counts["skipped_duplicate"] = skipped_dup
        counts["rejected"] = sum(rejected.values())
        # Per-reason breakdown so a bad heuristic is visible in the run log.
        for reason, n in sorted(rejected.items()):
            counts[f"rejected_{reason}"] = n
        counts["total_seen"] = len(terms)
        return counts
