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

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterable

from rapidfuzz import fuzz, process
from tqdm import tqdm

from .db import run_record
from .ollama_client import OllamaClient, OllamaError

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
    client: OllamaClient,
    batch_size: int = BATCH_SIZE,
    fuzzy_merge_threshold: int = 92,
    workers: int = 1,
) -> dict[str, int]:
    """Process all raw_terms with no lemma assigned."""
    rows = conn.execute(
        "SELECT id, raw_text FROM raw_terms WHERE lemma_id IS NULL AND skipped = 0"
    ).fetchall()

    with run_record(conn, "normalize", model=client.model) as counts:
        processed = 0
        skipped = 0
        new_lemmas = 0
        merged_to_existing = 0
        llm_failures = 0

        # Pre-load existing canonicals for fuzzy merge against past runs
        existing = {
            row["canonical"]: row["id"]
            for row in conn.execute("SELECT id, canonical FROM lemmas").fetchall()
        }

        batches = list(_chunks(rows, batch_size))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_normalize_batch, client, [r["raw_text"] for r in batch]): batch
                for batch in batches
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="normalize"):
                batch = futures[future]
                try:
                    results = future.result()
                except OllamaError as exc:
                    llm_failures += 1
                    tqdm.write(f"[warn] batch failed, skipping: {exc}")
                    continue

                if len(results) != len(batch):
                    llm_failures += 1
                    tqdm.write(
                        f"[warn] batch length mismatch ({len(results)} vs {len(batch)}), skipping"
                    )
                    continue

                for raw_row, result in zip(batch, results):
                    raw_id = raw_row["id"]
                    if result.get("skip"):
                        conn.execute(
                            "UPDATE raw_terms SET skipped = 1, skip_reason = 'llm_junk' "
                            "WHERE id = ?",
                            (raw_id,),
                        )
                        skipped += 1
                        continue

                    canonical = (result.get("canonical") or "").strip().lower()
                    if not canonical:
                        conn.execute(
                            "UPDATE raw_terms SET skipped = 1, skip_reason = 'empty_canonical' "
                            "WHERE id = ?",
                            (raw_id,),
                        )
                        skipped += 1
                        continue

                    language = (result.get("language") or "").strip().lower() or None

                    # Fuzzy match against existing canonicals to catch near-duplicates
                    # the LLM didn't collapse on its own.
                    lemma_id = existing.get(canonical)
                    if lemma_id is None and existing:
                        match = process.extractOne(
                            canonical,
                            existing.keys(),
                            scorer=fuzz.WRatio,
                            score_cutoff=fuzzy_merge_threshold,
                        )
                        if match is not None:
                            lemma_id = existing[match[0]]
                            merged_to_existing += 1

                    if lemma_id is None:
                        cur = conn.execute(
                            "INSERT INTO lemmas (canonical, source_language) "
                            "VALUES (?, ?)",
                            (canonical, language),
                        )
                        lemma_id = cur.lastrowid
                        existing[canonical] = lemma_id
                        new_lemmas += 1

                    conn.execute(
                        "UPDATE raw_terms SET lemma_id = ? WHERE id = ?",
                        (lemma_id, raw_id),
                    )
                    processed += 1

                conn.commit()  # commit per-batch so partial progress survives crashes

        counts["processed"] = processed
        counts["skipped"] = skipped
        counts["new_lemmas"] = new_lemmas
        counts["merged_to_existing"] = merged_to_existing
        counts["llm_batch_failures"] = llm_failures
        return counts


def _normalize_batch(client: OllamaClient, raws: list[str]) -> list[dict]:
    prompt = (
        "Entries to normalize (one per line, in order):\n"
        + "\n".join(f"{i+1}. {r}" for i, r in enumerate(raws))
    )
    out = client.generate_json(prompt, system=NORMALIZE_SYSTEM)
    results = out.get("results", [])
    if not isinstance(results, list):
        raise OllamaError(f"Expected 'results' array, got: {type(results).__name__}")
    return results


def _chunks(seq: list, n: int) -> Iterable[list]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]
