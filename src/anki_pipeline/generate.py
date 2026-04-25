"""Stage 3: generate card content for each lemma.

For every lemma without a card, ask the LLM for:
  - a concise definition (one short sentence)
  - one or more meanings (sense + example sentence per meaning)

Cards are kept simple per the requirements: no phonetic transcription,
no etymology — just definition, meanings, examples.

We do NOT batch this stage. Per-lemma calls keep prompts small and make
individual failures cheap to retry. Use --workers to run concurrent calls.
"""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from .db import run_record
from .ollama_client import OllamaClient, OllamaError

GENERATE_SYSTEM = """\
You are a concise dictionary writer. For the given English word or phrase, \
produce a flashcard payload as strict JSON.

Schema:
{
  "definition": "one short sentence, plain language, no examples",
  "meanings": [
    {"sense": "short label for this sense (e.g. 'noun: a feeling of empathy')", \
"example": "one natural English sentence using the word in this sense"}
  ]
}

Rules:
- A word may have multiple meanings. Include each common, distinct meaning \
as its own entry in "meanings". Don't pad with rare/archaic senses.
- Most words have 1-3 meanings. Cap at 4.
- "sense" should start with the part of speech if relevant ("verb: ...", \
"noun: ...").
- Examples must actually use the word/phrase, not just describe it.
- Keep everything in English. Do not include translations.
- No markdown, no quotes around the whole response, just JSON.\
"""


def generate(
    conn: sqlite3.Connection,
    client: OllamaClient,
    limit: int | None = None,
    workers: int = 1,
) -> dict[str, int]:
    """Generate card content for lemmas that don't have a card yet."""
    sql = """
        SELECT l.id, l.canonical
        FROM lemmas l
        LEFT JOIN cards c ON c.lemma_id = l.id
        WHERE c.id IS NULL
        ORDER BY l.id
    """
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    rows = conn.execute(sql).fetchall()

    with run_record(conn, "generate", model=client.model) as counts:
        ok = 0
        failed = 0

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_generate_one, client, row["canonical"]): row
                for row in rows
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="generate"):
                row = futures[future]
                try:
                    payload = future.result()
                except OllamaError as exc:
                    failed += 1
                    tqdm.write(f"[warn] {row['canonical']!r}: {exc}")
                    continue

                conn.execute(
                    "INSERT INTO cards (lemma_id, content_json, model) VALUES (?, ?, ?)",
                    (row["id"], json.dumps(payload, ensure_ascii=False), client.model),
                )
                conn.commit()
                ok += 1

        counts["generated"] = ok
        counts["failed"] = failed
        return counts


def _generate_one(client: OllamaClient, word: str) -> dict:
    prompt = f'Word or phrase: "{word}"\n\nReturn the JSON card payload.'
    out = client.generate_json(prompt, system=GENERATE_SYSTEM)
    # Validate shape; raise if the model gave us something unusable.
    if "definition" not in out or "meanings" not in out:
        raise OllamaError(f"Missing required fields: {out!r}")
    if not isinstance(out["meanings"], list) or not out["meanings"]:
        raise OllamaError(f"meanings must be a non-empty list: {out!r}")
    for m in out["meanings"]:
        if "sense" not in m or "example" not in m:
            raise OllamaError(f"Bad meaning entry: {m!r}")
    return out
