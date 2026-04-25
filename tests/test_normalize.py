"""Tests for the normalize stage using a fake Ollama client."""

from __future__ import annotations

from pathlib import Path

import pytest

from anki_pipeline import db
from anki_pipeline.normalize import normalize
from anki_pipeline.ollama_client import OllamaError

from conftest import FakeOllamaClient


def _seed_raw_terms(conn, terms: list[str]) -> None:
    for i, t in enumerate(terms):
        conn.execute(
            "INSERT INTO raw_terms (source_file, row_index, raw_text) VALUES (?, ?, ?)",
            ("test.xlsx", i, t),
        )
    conn.commit()


def test_normalize_creates_lemmas_and_links_raw_terms(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_raw_terms(conn, ["empath", "sermek", "tablecloth"])

    fake = FakeOllamaClient(
        responses=[
            {
                "results": [
                    {"raw": "empath", "canonical": "empath", "language": "en", "skip": False},
                    {"raw": "sermek", "canonical": "to spread out", "language": "tr", "skip": False},
                    {"raw": "tablecloth", "canonical": "tablecloth", "language": "en", "skip": False},
                ]
            }
        ]
    )

    counts = normalize(conn, fake, batch_size=10)
    assert counts["new_lemmas"] == 3
    assert counts["processed"] == 3
    assert counts["skipped"] == 0

    lemmas = {
        r["canonical"]: r["source_language"]
        for r in conn.execute("SELECT canonical, source_language FROM lemmas").fetchall()
    }
    assert lemmas == {"empath": "en", "to spread out": "tr", "tablecloth": "en"}


def test_normalize_dedupes_via_canonical(tmp_path: Path):
    """LLM maps both 'archaic' and 'arhaic' to 'archaic' -> one lemma, two raw_terms."""
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_raw_terms(conn, ["archaic", "arhaic"])

    fake = FakeOllamaClient(
        responses=[
            {
                "results": [
                    {"raw": "archaic", "canonical": "archaic", "language": "en", "skip": False},
                    {"raw": "arhaic", "canonical": "archaic", "language": "en", "skip": False},
                ]
            }
        ]
    )

    counts = normalize(conn, fake, batch_size=10)
    assert counts["new_lemmas"] == 1
    assert counts["processed"] == 2

    # Both raw_terms point at the same lemma
    lemma_ids = {
        r["lemma_id"] for r in conn.execute("SELECT lemma_id FROM raw_terms").fetchall()
    }
    assert len(lemma_ids) == 1


def test_normalize_fuzzy_merges_near_duplicates(tmp_path: Path):
    """LLM produces 'archaic' and 'archaick' as separate canonicals; fuzzy merge collapses them."""
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_raw_terms(conn, ["archaic", "archaick"])

    fake = FakeOllamaClient(
        responses=[
            {
                "results": [
                    {"raw": "archaic", "canonical": "archaic", "language": "en", "skip": False},
                    {"raw": "archaick", "canonical": "archaick", "language": "en", "skip": False},
                ]
            }
        ]
    )

    counts = normalize(conn, fake, batch_size=10, fuzzy_merge_threshold=85)
    assert counts["new_lemmas"] == 1
    assert counts["merged_to_existing"] == 1


def test_normalize_handles_skip_flag(tmp_path: Path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_raw_terms(conn, ["q", "real_word"])

    fake = FakeOllamaClient(
        responses=[
            {
                "results": [
                    {"raw": "q", "canonical": "", "language": "en", "skip": True},
                    {"raw": "real_word", "canonical": "real word", "language": "en", "skip": False},
                ]
            }
        ]
    )

    counts = normalize(conn, fake, batch_size=10)
    assert counts["skipped"] == 1
    assert counts["new_lemmas"] == 1

    skipped_row = conn.execute(
        "SELECT skipped, skip_reason FROM raw_terms WHERE raw_text = 'q'"
    ).fetchone()
    assert skipped_row["skipped"] == 1
    assert skipped_row["skip_reason"] == "llm_junk"


def test_normalize_is_idempotent_on_rerun(tmp_path: Path):
    """Already-normalized raw_terms aren't re-sent to the LLM."""
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_raw_terms(conn, ["alpha"])

    fake = FakeOllamaClient(
        responses=[
            {"results": [{"raw": "alpha", "canonical": "alpha", "language": "en", "skip": False}]}
        ]
    )
    normalize(conn, fake, batch_size=10)

    # No more responses queued; if the second run hits the LLM the fake will raise.
    fake2 = FakeOllamaClient(responses=[])
    counts = normalize(conn, fake2, batch_size=10)
    assert counts["processed"] == 0
    assert fake2.calls == []


def test_normalize_survives_batch_failure(tmp_path: Path):
    """A single bad LLM batch shouldn't abort the whole run."""
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_raw_terms(conn, ["a1", "a2", "b1", "b2"])

    fake = FakeOllamaClient(
        responses=[
            OllamaError("boom"),  # first batch fails
            {
                "results": [
                    {"raw": "b1", "canonical": "b1", "language": "en", "skip": False},
                    {"raw": "b2", "canonical": "b2", "language": "en", "skip": False},
                ]
            },
        ]
    )

    counts = normalize(conn, fake, batch_size=2)
    assert counts["llm_batch_failures"] == 1
    assert counts["processed"] == 2  # second batch succeeded

    # The failed batch's raw_terms remain unprocessed and can be retried later.
    pending = conn.execute(
        "SELECT COUNT(*) FROM raw_terms WHERE lemma_id IS NULL AND skipped = 0"
    ).fetchone()[0]
    assert pending == 2
