"""Stage 4: export cards to a .apkg Anki deck.

Uses genanki. We define one Note model with three fields:
  - Word (canonical headword, used as the front)
  - Definition
  - Meanings (HTML list of sense + example pairs)

The card template is intentionally simple — front shows the word, back
shows definition + meanings.
"""

from __future__ import annotations

import html
import json
import sqlite3
from pathlib import Path

import genanki

from .db import run_record

# Stable IDs so re-exports update the same deck/model in Anki rather than
# creating duplicates. Generated once with random.randrange(1<<30, 1<<31).
MODEL_ID = 1607392319
DECK_ID = 2059400110

CARD_CSS = """\
.card {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 18px;
  text-align: left;
  color: #222;
  background: #fafafa;
  padding: 16px;
}
.word { font-size: 28px; font-weight: 600; margin-bottom: 8px; }
.def  { font-size: 17px; color: #444; margin-bottom: 12px; }
.meaning { margin: 10px 0; padding: 8px 10px; background: #fff;
           border-left: 3px solid #888; border-radius: 4px; }
.sense { font-weight: 600; color: #333; }
.example { color: #555; font-style: italic; margin-top: 4px; }
"""

FRONT_TEMPLATE = '<div class="word">{{Word}}</div>'

BACK_TEMPLATE = """\
<div class="word">{{Word}}</div>
<hr>
<div class="def">{{Definition}}</div>
{{Meanings}}
"""


def _build_model() -> genanki.Model:
    return genanki.Model(
        MODEL_ID,
        "Dictionary History (Simple)",
        fields=[
            {"name": "Word"},
            {"name": "Definition"},
            {"name": "Meanings"},
        ],
        templates=[
            {
                "name": "Card 1",
                "qfmt": FRONT_TEMPLATE,
                "afmt": BACK_TEMPLATE,
            }
        ],
        css=CARD_CSS,
    )


def _render_meanings(meanings: list[dict]) -> str:
    parts = []
    for m in meanings:
        sense = html.escape(m.get("sense", ""))
        example = html.escape(m.get("example", ""))
        parts.append(
            f'<div class="meaning">'
            f'<div class="sense">{sense}</div>'
            f'<div class="example">{example}</div>'
            f"</div>"
        )
    return "".join(parts)


def export(
    conn: sqlite3.Connection,
    output_path: Path,
    deck_name: str = "Dictionary History",
) -> dict[str, int]:
    """Build a .apkg from all cards currently in the DB."""
    rows = conn.execute(
        "SELECT l.canonical, c.content_json "
        "FROM cards c JOIN lemmas l ON l.id = c.lemma_id "
        "ORDER BY l.canonical"
    ).fetchall()

    with run_record(conn, "export") as counts:
        model = _build_model()
        deck = genanki.Deck(DECK_ID, deck_name)

        added = 0
        bad = 0
        for row in rows:
            try:
                payload = json.loads(row["content_json"])
            except json.JSONDecodeError:
                bad += 1
                continue

            note = genanki.Note(
                model=model,
                fields=[
                    row["canonical"],
                    payload.get("definition", ""),
                    _render_meanings(payload.get("meanings", [])),
                ],
                # GUID derived from canonical -> stable across re-exports,
                # so existing Anki cards get *updated* not duplicated.
                guid=genanki.guid_for(row["canonical"]),
            )
            deck.add_note(note)
            added += 1

        package = genanki.Package(deck)
        package.write_to_file(str(output_path))

        counts["cards_added"] = added
        counts["cards_skipped_bad_json"] = bad
        counts["output_path"] = str(output_path)
        return counts
