"""Stage 3: generate card content for each lemma.

For every lemma without a card, ask the LLM for:
  - a concise definition (one short sentence)
  - one or more meanings (sense + example sentence per meaning)
  - an IPA transcription, but only when CMUdict doesn't already have one

We do NOT batch this stage. Per-lemma calls keep prompts small and make
individual failures cheap to retry. Use --workers to run concurrent calls.
"""

from __future__ import annotations

import json
import sqlite3

from .db import run_record
from .llm import LLMClient, LLMError, validate
from .matching import example_uses_headword, headword_stems
from .phonetics import to_ipa
from .runner import run_stage
from .schemas import CardPayload, CardPayloadWithIPA

GENERATE_SYSTEM = """\
You write vocabulary flashcards for a serious English learner. Your job is not \
to define the word — it is to show the learner the situations the word actually \
belongs to, so they know when to reach for it. Return strict JSON.

Schema:
{
  "definition": "one short sentence, plain language, no examples",
  "meanings": [
    {"sense": "short label, e.g. 'noun: a feeling of shared emotion'",
     "example": "a sentence that uses the word in a concrete situation",
     "context": "when and where this sense is actually used"}
  ]
}

THE EXAMPLE IS THE CARD. Write it so a learner who covered the definition \
could still infer the meaning from the situation alone.
- Ground it in a specific scene with a real speaker, stakes, or consequence. \
Not "She reads a daily newspaper" — nothing there teaches the word.
- Use the collocations the word genuinely travels with. "level" an accusation, \
"clear" your throat, "break" a habit. The surrounding words are half of what \
the learner needs to learn.
- One sentence, 8-20 words. Long enough to carry a situation, short enough to \
recall.
- The word must physically appear in the sentence, in a form recognisable from \
the headword. Inflections are fine ("running" for "run"); suppletive forms are \
not ("went" for "go") — a learner scanning the card should see the word.

"context" is a brief usage note, not a second definition. Say the register \
(formal, legal, medical, slang, dated), the typical setting, or the pattern the \
word appears in — "mostly in news and legal writing; usually 'face an \
accusation of'". Omit it only when the sense is fully neutral and patternless.

SENSES MUST BELONG TO THIS HEADWORD.
- Do not give a sense that really belongs to a related word. "accusation" is a \
noun; "to accuse someone" is not one of its senses. If you catch yourself \
writing an example built on a different word, drop that meaning entirely.
- Include only senses you are confident are real and current. Do not invent a \
figurative sense to fill a slot. One well-taught meaning beats three where two \
are guesses.
- Most words need 1-3 meanings. Cap at 4. Skip rare and archaic senses.
- "sense" starts with the part of speech where relevant ("verb: ...").

Keep everything in English. No translations, no markdown, just JSON.\
"""

# Appended only when CMUdict had no pronunciation for the headword, so we don't
# spend tokens on an IPA we can already produce locally for free.
IPA_RULE = """

Additionally, include an "ipa" field: a broad IPA transcription of the word in \
General American English. Do not wrap it in slashes or brackets.\
"""


def generate(
    conn: sqlite3.Connection,
    client: LLMClient,
    limit: int | None = None,
    workers: int = 1,
    max_attempts: int = 3,
) -> dict[str, int]:
    """Generate card content for lemmas that don't have a card yet."""
    sql = """
        SELECT l.id, l.canonical
        FROM lemmas l
        LEFT JOIN cards c ON c.lemma_id = l.id
        WHERE c.id IS NULL AND l.attempts < ?
        ORDER BY l.id
    """
    params: list = [max_attempts]
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    rows = conn.execute(sql, params).fetchall()

    with run_record(conn, "generate", model=client.model) as counts:
        stats = {"cmudict": 0, "llm": 0, "none": 0, "dropped": 0}

        def work(row):
            # Free local lookup first — most headwords never need the LLM here.
            phonetic = to_ipa(row["canonical"])
            payload = _generate_one(client, row["canonical"], need_ipa=phonetic is None)
            return phonetic, payload

        def handle(row, result) -> None:
            phonetic, payload = result
            source = "cmudict" if phonetic else None
            if phonetic is None:
                phonetic = (payload.pop("ipa", "") or "").strip() or None
                source = "llm" if phonetic else None
            stats[source or "none"] += 1
            stats["dropped"] += payload.pop("_dropped", 0)

            conn.execute(
                "UPDATE lemmas SET phonetic = ?, phonetic_source = ? WHERE id = ?",
                (phonetic, source, row["id"]),
            )
            conn.execute(
                "INSERT INTO cards (lemma_id, content_json, model) VALUES (?, ?, ?)",
                (row["id"], json.dumps(payload, ensure_ascii=False), client.model),
            )
            conn.commit()

        result = run_stage(
            list(rows), work, handle, workers=workers, desc="generate",
            catch=(LLMError,),
        )

        for row, exc in result.failures:
            conn.execute(
                "UPDATE lemmas SET attempts = attempts + 1, last_error = ? WHERE id = ?",
                (str(exc)[:500], row["id"]),
            )
        conn.commit()

        counts["generated"] = result.ok
        counts["failed"] = result.failed
        counts["phonetic_from_cmudict"] = stats["cmudict"]
        counts["phonetic_from_llm"] = stats["llm"]
        counts["phonetic_missing"] = stats["none"]
        counts["meanings_dropped_no_headword"] = stats["dropped"]
        return counts


def _generate_one(client: LLMClient, word: str, need_ipa: bool = False) -> dict:
    schema = CardPayloadWithIPA if need_ipa else CardPayload
    system = GENERATE_SYSTEM + (IPA_RULE if need_ipa else "")
    prompt = f'Word or phrase: "{word}"\n\nReturn the JSON card payload.'

    out = client.generate_json(prompt, system=system, schema=schema)
    payload = validate(out, schema).model_dump()

    # The prompt asks for examples that use the word; nothing enforced it. Drop
    # meanings whose example only *describes* the word.
    stems = headword_stems(word)
    kept = [
        m for m in payload["meanings"] if example_uses_headword(m["example"], stems)
    ]
    if not kept:
        raise LLMError(f"No example sentence for {word!r} actually used the word")

    payload["_dropped"] = len(payload["meanings"]) - len(kept)
    payload["meanings"] = kept
    return payload
