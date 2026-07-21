"""Stage 2: normalize raw_terms into canonical lemmas.

For each unprocessed raw term, ask the LLM to:
  - correct typos
  - strip parenthetical glosses, e.g. 'sowwie (sorry)' -> just one canonical form
  - translate non-English to English (cards are English-only by design)
  - flag junk (single chars, gibberish) for skipping

We batch terms per LLM call to amortize overhead. After the LLM returns
canonical forms, we use rapidfuzz to merge near-duplicates that the LLM
produced as separate canonicals (e.g. it normalized 'arhaic' and 'archaic'
both to 'archaic' — same canonical, fine — but it might also produce
'I apologize' and 'I'm sorry' from variants of 'sowwie', which fuzzy
match catches).
"""

from __future__ import annotations

import sqlite3
from typing import Iterable

from rapidfuzz import fuzz, process

from .db import run_record
from .llm import LLMClient, LLMError, validate
from .runner import run_stage
from .schemas import NormalizeResult

BATCH_SIZE = 20  # terms per LLM call

NORMALIZE_SYSTEM = """\
You are a careful lexicographer. You receive a list of raw entries from a \
user's dictionary search history. The entries may contain typos, parenthetical \
glosses, or words in Turkish or English. Your job is to produce a single \
canonical English headword for each entry, or mark it as junk.

Rules:
- If the entry is English with a typo, return the corrected English word.
- If the entry is in Turkish (or any non-English language), return the most \
common English translation as the canonical form.
- If the entry has a parenthetical gloss like "sowwie (sorry)", use the gloss \
or the corrected core word, whichever is the real lookup target. Prefer the \
gloss when it clarifies a misspelling or slang.
- For multi-word phrases, keep them as phrases (e.g. "kusura bakma" -> \
"excuse me" or "I'm sorry").
- If the entry is gibberish, a single letter, or not a real word/phrase in \
any language, set "skip": true.
- The "language" field is the language of the ORIGINAL raw entry (en, tr, \
or other ISO code), NOT the canonical output language. The canonical is \
ALWAYS English.

Output strict JSON with this exact shape:
{"results": [{"raw": "<original>", "canonical": "<english headword>", "language": "<iso>", "skip": false}, ...]}
The "results" array MUST be the same length and same order as the input.\
"""


def normalize(
    conn: sqlite3.Connection,
    client: LLMClient,
    batch_size: int = BATCH_SIZE,
    fuzzy_merge_threshold: int = 92,
    workers: int = 1,
    max_attempts: int = 3,
) -> dict[str, int]:
    """Process all raw_terms with no lemma assigned."""
    rows = conn.execute(
        "SELECT id, raw_text FROM raw_terms "
        "WHERE lemma_id IS NULL AND skipped = 0 AND attempts < ?",
        (max_attempts,),
    ).fetchall()

    with run_record(conn, "normalize", model=client.model) as counts:
        state = _State(
            conn=conn,
            fuzzy_merge_threshold=fuzzy_merge_threshold,
            # Pre-load existing canonicals for fuzzy merge against past runs.
            existing={
                row["canonical"]: row["id"]
                for row in conn.execute("SELECT id, canonical FROM lemmas").fetchall()
            },
        )

        batches = list(_chunks(list(rows), batch_size))
        result = run_stage(
            batches,
            lambda batch: _normalize_batch(client, [r["raw_text"] for r in batch]),
            state.apply_batch,
            workers=workers,
            desc="normalize",
            catch=(LLMError,),
        )

        # A failed batch used to discard all 20 terms. Retry each one alone so
        # a single unparseable entry can't take its nineteen neighbours down.
        singles = [[row] for batch, _ in result.failures for row in batch]
        recovered = 0
        failed_after_retry = 0
        if singles:
            retry = run_stage(
                singles,
                lambda batch: _normalize_batch(client, [r["raw_text"] for r in batch]),
                state.apply_batch,
                workers=workers,
                desc="normalize (retry)",
                catch=(LLMError,),
            )
            recovered = retry.ok
            failed_after_retry = retry.failed
            for batch, exc in retry.failures:
                state.record_failure(batch, exc)

        conn.commit()

        counts["processed"] = state.processed
        counts["skipped"] = state.skipped
        counts["new_lemmas"] = state.new_lemmas
        counts["merged_to_existing"] = state.merged_to_existing
        counts["batch_failures"] = result.failed
        counts["retried_individually"] = len(singles)
        counts["retry_recovered"] = recovered
        counts["failed_after_retry"] = failed_after_retry
        return counts


class _State:
    """Main-thread DB writer for the normalize stage.

    Holds the running counters and the canonical->lemma_id cache so the fuzzy
    merge sees lemmas created earlier in the same run.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        fuzzy_merge_threshold: int,
        existing: dict[str, int],
    ) -> None:
        self.conn = conn
        self.fuzzy_merge_threshold = fuzzy_merge_threshold
        self.existing = existing
        self.processed = 0
        self.skipped = 0
        self.new_lemmas = 0
        self.merged_to_existing = 0

    def apply_batch(self, batch: list, results: list[dict]) -> None:
        for raw_row, result in zip(batch, results):
            self._apply_one(raw_row, result)
        # Commit per batch so partial progress survives a crash.
        self.conn.commit()

    def _apply_one(self, raw_row, result: dict) -> None:
        raw_id = raw_row["id"]
        if result.get("skip"):
            self._skip(raw_id, "llm_junk")
            return

        canonical = (result.get("canonical") or "").strip().lower()
        if not canonical:
            self._skip(raw_id, "empty_canonical")
            return

        language = (result.get("language") or "").strip().lower() or None

        # Fuzzy match against existing canonicals to catch near-duplicates the
        # LLM didn't collapse on its own.
        lemma_id = self.existing.get(canonical)
        if lemma_id is None and self.existing:
            match = process.extractOne(
                canonical,
                self.existing.keys(),
                scorer=fuzz.WRatio,
                score_cutoff=self.fuzzy_merge_threshold,
            )
            if match is not None:
                lemma_id = self.existing[match[0]]
                self.merged_to_existing += 1

        if lemma_id is None:
            cur = self.conn.execute(
                "INSERT INTO lemmas (canonical, source_language) VALUES (?, ?)",
                (canonical, language),
            )
            lemma_id = cur.lastrowid
            self.existing[canonical] = lemma_id
            self.new_lemmas += 1

        self.conn.execute(
            "UPDATE raw_terms SET lemma_id = ? WHERE id = ?", (lemma_id, raw_id)
        )
        self.processed += 1

    def _skip(self, raw_id: int, reason: str) -> None:
        self.conn.execute(
            "UPDATE raw_terms SET skipped = 1, skip_reason = ? WHERE id = ?",
            (reason, raw_id),
        )
        self.skipped += 1

    def record_failure(self, batch: list, exc: BaseException) -> None:
        """Bump attempts so a permanently bad term stops being retried."""
        for row in batch:
            self.conn.execute(
                "UPDATE raw_terms SET attempts = attempts + 1, last_error = ? "
                "WHERE id = ?",
                (str(exc)[:500], row["id"]),
            )


def _normalize_batch(client: LLMClient, raws: list[str]) -> list[dict]:
    prompt = (
        "Entries to normalize (one per line, in order):\n"
        + "\n".join(f"{i+1}. {r}" for i, r in enumerate(raws))
    )
    out = client.generate_json(prompt, system=NORMALIZE_SYSTEM, schema=NormalizeResult)
    results = [entry.model_dump() for entry in validate(out, NormalizeResult).results]
    # Checked here, on the worker thread, so a mismatch is caught by run_stage
    # and routed into the per-item retry rather than aborting the stage.
    if len(results) != len(raws):
        raise LLMError(f"batch length mismatch ({len(results)} vs {len(raws)})")
    return results


def _chunks(seq: list, n: int) -> Iterable[list]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]
