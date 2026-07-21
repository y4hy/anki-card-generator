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


def _terms_in(prompt: str) -> list[str]:
    """Pull the term list back out of a normalize prompt (numbered, one per line)."""
    return [line.split(". ", 1)[1] for line in prompt.splitlines()[1:]]


def _echo(terms: list[str]) -> dict:
    return {
        "results": [
            {"raw": t, "canonical": t, "language": "en", "skip": False} for t in terms
        ]
    }


def test_normalize_retries_failed_batch_per_item(tmp_path: Path):
    """A failed batch is re-tried one term at a time, not discarded wholesale."""
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_raw_terms(conn, ["a1", "a2", "b1", "b2"])

    def responder(prompt: str, system: str | None) -> dict:
        terms = _terms_in(prompt)
        # The multi-term batch containing a1 fails; the same terms alone succeed.
        if len(terms) > 1 and "a1" in terms:
            raise OllamaError("boom")
        return _echo(terms)

    fake = FakeOllamaClient(responder=responder)
    counts = normalize(conn, fake, batch_size=2)

    assert counts["batch_failures"] == 1
    assert counts["retried_individually"] == 2
    assert counts["retry_recovered"] == 2
    # All four terms land, despite the batch failure.
    assert counts["processed"] == 4
    pending = conn.execute(
        "SELECT COUNT(*) FROM raw_terms WHERE lemma_id IS NULL AND skipped = 0"
    ).fetchone()[0]
    assert pending == 0


def test_normalize_records_attempts_for_terms_that_fail_alone(tmp_path: Path):
    """A term that fails even individually is counted and its attempts bumped."""
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_raw_terms(conn, ["poison", "good"])

    def responder(prompt: str, system: str | None) -> dict:
        terms = _terms_in(prompt)
        if "poison" in terms:
            raise OllamaError("always bad")
        return _echo(terms)

    fake = FakeOllamaClient(responder=responder)
    counts = normalize(conn, fake, batch_size=2)

    assert counts["failed_after_retry"] == 1
    assert counts["processed"] == 1  # "good" still got through

    row = conn.execute(
        "SELECT attempts, last_error FROM raw_terms WHERE raw_text = 'poison'"
    ).fetchone()
    assert row["attempts"] == 1
    assert "always bad" in row["last_error"]


def test_normalize_stops_retrying_after_max_attempts(tmp_path: Path):
    """Exhausted terms drop out of the work query instead of retrying forever."""
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    _seed_raw_terms(conn, ["poison"])

    def responder(prompt: str, system: str | None) -> dict:
        raise OllamaError("always bad")

    fake = FakeOllamaClient(responder=responder)
    for _ in range(2):
        normalize(conn, fake, batch_size=1, max_attempts=2)

    assert (
        conn.execute("SELECT attempts FROM raw_terms").fetchone()["attempts"] == 2
    )

    # Third run must not call the LLM at all.
    fake2 = FakeOllamaClient(responses=[])
    counts = normalize(conn, fake2, batch_size=1, max_attempts=2)
    assert fake2.calls == []
    assert counts["processed"] == 0
