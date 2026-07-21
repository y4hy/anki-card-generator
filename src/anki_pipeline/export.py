"""Stage 4: export cards to a .apkg Anki deck.

Uses genanki. We define one Note model with four fields:
  - Word (canonical headword, used as the front)
  - Phonetic (IPA, without slashes — the template adds them)
  - Definition
  - Meanings (HTML list of sense + example pairs)

The front shows the word and its pronunciation; the back adds the definition
and a numbered list of senses, each with an example that bolds the headword.
"""

from __future__ import annotations

import html
import json
import sqlite3
from pathlib import Path

import genanki

from .db import run_record
from .matching import find_spans, headword_stems

# Stable IDs so re-exports update the same deck/model in Anki rather than
# creating duplicates. Generated once with random.randrange(1<<30, 1<<31).
#
# MODEL_ID changed when the Phonetic field was added: reusing the old ID with a
# different field list risks scrambling content in an already-synced
# collection. This is a new note type — delete the old deck in Anki and import
# fresh.
MODEL_ID = 1745986894
DECK_ID = 2059400110

MODEL_NAME = "Dictionary History v2"

CARD_CSS = """\
/* Colours live in custom properties so light/dark is one override block.
   Anki desktop and AnkiMobile put .nightMode on the container; AnkiDroid and
   web reviewers honour prefers-color-scheme. Both are handled. */
:root {
  --bg: #fafaf8;
  --surface: #ffffff;
  --text: #1f2328;
  --muted: #5c6773;
  --accent: #3f6ea8;
  --accent-soft: #e8eef6;
  --border: #e2e5e9;
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: #1c1f24;
    --surface: #24282f;
    --text: #e6e9ed;
    --muted: #9aa4b1;
    --accent: #7fa9dd;
    --accent-soft: #2b3542;
    --border: #333942;
  }
}

.card.nightMode, .nightMode .card, .night_mode .card {
  --bg: #1c1f24;
  --surface: #24282f;
  --text: #e6e9ed;
  --muted: #9aa4b1;
  --accent: #7fa9dd;
  --accent-soft: #2b3542;
  --border: #333942;
}

.card {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: 17px;
  line-height: 1.55;
  text-align: left;
  color: var(--text);
  background: var(--bg);
  padding: 20px 16px;
}

/* Keep long definitions from running edge-to-edge on a desktop monitor. */
.entry { max-width: 34em; margin: 0 auto; }

/* The headword is centred; the definition and senses below stay left-aligned,
   since centred prose gets hard to track once it wraps to a second line. */
.headword { margin-bottom: 14px; text-align: center; }
.word { font-size: 30px; font-weight: 600; letter-spacing: -0.01em; }
.phonetic {
  font-family: "Charis SIL", "Doulos SIL", "Gentium Plus", Georgia, serif;
  font-size: 17px;
  color: var(--muted);
  margin-top: 2px;
}

hr { border: 0; border-top: 1px solid var(--border); margin: 14px 0; }

.definition { font-size: 17px; color: var(--text); margin-bottom: 16px; }

.meanings { list-style: none; margin: 0; padding: 0; counter-reset: sense; }
.meaning {
  counter-increment: sense;
  position: relative;
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent);
  border-radius: 6px;
  padding: 10px 12px 10px 34px;
  margin: 0 0 10px 0;
}
/* Numbering via a counter keeps the markup a clean <ol> without list markers
   fighting the card background. */
.meaning::before {
  content: counter(sense);
  position: absolute;
  left: 12px;
  top: 10px;
  font-size: 13px;
  font-weight: 600;
  color: var(--muted);
}

.pos {
  display: inline-block;
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--accent);
  background: var(--accent-soft);
  border-radius: 3px;
  padding: 1px 6px;
  margin-right: 6px;
  vertical-align: 1px;
}

.sense { font-weight: 600; }
.example { color: var(--muted); font-style: italic; margin: 6px 0 0 0; }
.example b { color: var(--text); font-style: italic; font-weight: 700; }

/* The usage note sits under the example, quieter than it — the example is what
   gets recalled, the note is what disambiguates it. Upright, to read as
   commentary rather than as a second example. */
.context {
  font-size: 14px;
  color: var(--muted);
  margin: 6px 0 0 0;
  padding-left: 8px;
  border-left: 2px solid var(--border);
}

@media (max-width: 500px) {
  .card { font-size: 16px; padding: 14px 12px; }
  .word { font-size: 26px; }
  .meaning { padding-left: 30px; }
}
"""

# {{#Phonetic}}...{{/Phonetic}} is Anki's conditional section: when the field
# is empty the whole block — slashes included — is omitted, so there's no
# stray "//" on words CMUdict and the LLM both missed.
_HEADWORD = """\
<div class="headword">
  <div class="word">{{Word}}</div>
  {{#Phonetic}}<div class="phonetic">/{{Phonetic}}/</div>{{/Phonetic}}
</div>"""

FRONT_TEMPLATE = f'<div class="entry">\n{_HEADWORD}\n</div>'

BACK_TEMPLATE = f"""\
<div class="entry">
{_HEADWORD}
  <hr>
  <div class="definition">{{{{Definition}}}}</div>
  {{{{Meanings}}}}
</div>"""


def _build_model() -> genanki.Model:
    return genanki.Model(
        MODEL_ID,
        MODEL_NAME,
        fields=[
            {"name": "Word"},
            {"name": "Phonetic"},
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


def _split_pos(sense: str) -> tuple[str, str]:
    """Separate a 'verb: to move quickly' sense into its part-of-speech chip.

    The generate prompt asks for that convention but doesn't guarantee it, so
    an unsplittable sense renders whole with no chip. The POS half is only
    accepted if it's short — a colon inside prose shouldn't become a chip.
    """
    head, sep, tail = sense.partition(":")
    if sep and tail.strip() and len(head.strip()) <= 20:
        return head.strip(), tail.strip()
    return "", sense.strip()


def _render_example(example: str, stems: list[str]) -> str:
    """Escape the example and bold the headword occurrences within it.

    Spans are located on the raw text and the markup spliced in around
    individually escaped segments — bolding after escaping could match inside
    an entity like `&amp;`.
    """
    out: list[str] = []
    cursor = 0
    for start, end in find_spans(example, stems):
        out.append(html.escape(example[cursor:start]))
        out.append(f"<b>{html.escape(example[start:end])}</b>")
        cursor = end
    out.append(html.escape(example[cursor:]))
    return "".join(out)


def _render_meanings(meanings: list[dict], word: str = "") -> str:
    stems = headword_stems(word)
    items = []
    for m in meanings:
        pos, sense = _split_pos(m.get("sense", ""))
        chip = f'<span class="pos">{html.escape(pos)}</span>' if pos else ""
        # Cards predating the context field, and models that skipped it, render
        # exactly as before rather than leaving an empty rule floating there.
        context = (m.get("context") or "").strip()
        note = f'<p class="context">{html.escape(context)}</p>' if context else ""
        items.append(
            '<li class="meaning">'
            f'{chip}<span class="sense">{html.escape(sense)}</span>'
            f'<p class="example">{_render_example(m.get("example", ""), stems)}</p>'
            f"{note}"
            "</li>"
        )
    if not items:
        return ""
    return f'<ol class="meanings">{"".join(items)}</ol>'


def export(
    conn: sqlite3.Connection,
    output_path: Path,
    deck_name: str = "Dictionary History",
) -> dict[str, int]:
    """Build a .apkg from all cards currently in the DB."""
    rows = conn.execute(
        "SELECT l.canonical, l.phonetic, c.content_json "
        "FROM cards c JOIN lemmas l ON l.id = c.lemma_id "
        "ORDER BY l.canonical"
    ).fetchall()

    with run_record(conn, "export") as counts:
        model = _build_model()
        deck = genanki.Deck(DECK_ID, deck_name)

        added = 0
        bad = 0
        with_phonetic = 0
        for row in rows:
            try:
                payload = json.loads(row["content_json"])
            except json.JSONDecodeError:
                bad += 1
                continue

            word = row["canonical"]
            phonetic = row["phonetic"] or ""
            if phonetic:
                with_phonetic += 1

            note = genanki.Note(
                model=model,
                fields=[
                    html.escape(word),
                    html.escape(phonetic),
                    html.escape(payload.get("definition", "")),
                    _render_meanings(payload.get("meanings", []), word),
                ],
                # GUID derived from canonical -> stable across re-exports,
                # so existing Anki cards get *updated* not duplicated.
                guid=genanki.guid_for(word),
            )
            deck.add_note(note)
            added += 1

        package = genanki.Package(deck)
        package.write_to_file(str(output_path))

        counts["cards_added"] = added
        counts["cards_skipped_bad_json"] = bad
        counts["cards_with_phonetic"] = with_phonetic
        counts["output_path"] = str(output_path)
        return counts
