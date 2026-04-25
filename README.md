# Dictionary History → Anki Pipeline

A privacy-focused, fully-local pipeline that turns dictionary search history into Anki flashcards using a local LLM via Ollama.

## What it does

1. **Ingests** an Excel/CSV export of dictionary search terms.
2. **Normalizes** entries with the LLM — fixes typos, strips parentheticals, deduplicates near-matches, translates Turkish to English where applicable.
3. **Tracks state** in SQLite so re-runs are idempotent (only new/unprocessed terms hit the LLM).
4. **Generates** card content via Ollama: definition, common meanings, one example sentence per meaning.
5. **Builds** an Anki `.apkg` deck.

All processing is local. No data leaves your machine.

## Pipeline architecture

```
Excel/CSV ─► ingest ─► SQLite (raw_terms)
                          │
                          ▼
                      normalize  ◄── Ollama
                          │
                          ▼
                  SQLite (lemmas, dedupe via canonical form)
                          │
                          ▼
                      generate  ◄── Ollama (structured JSON)
                          │
                          ▼
                  SQLite (cards)
                          │
                          ▼
                       export ─► deck.apkg
```

Each stage is a separate command. State in SQLite makes every stage resumable: kill it mid-run, fix a bug, re-run — only unprocessed rows are touched.

## Install

Requires Python 3.10+ and a running Ollama instance with a model pulled.

```bash
cd anki_pipeline
pip install -e .
ollama pull llama3.1:8b   # or any model you prefer
```

## Usage

```bash
# 1. Ingest the Excel export into SQLite
anki-pipeline ingest /path/to/History_Export.xlsx

# 2. Normalize terms (typo correction, dedup, language detection)
anki-pipeline normalize --model llama3.1:8b --workers 4

# 3. Generate card content
anki-pipeline generate --model llama3.1:8b --workers 4

# 4. Export to .apkg
anki-pipeline export --output deck.apkg --deck-name "Dictionary History"

# Or run all four in sequence:
anki-pipeline run-all /path/to/History_Export.xlsx --output deck.apkg
```

State lives in `./pipeline.db` (override with `--db`). Delete it to start over.

## Database schema

- **raw_terms** — every term as it appeared in the source file, with its row index. Append-only.
- **lemmas** — one row per canonical/normalized term. Multiple `raw_terms` can map to one lemma. This is where dedup happens.
- **cards** — one row per generated card, joined to a lemma. JSON column holds meanings + examples.
- **runs** — audit log of pipeline invocations (timestamp, stage, model, counts).

## Re-running

The pipeline is idempotent at every stage:
- `ingest` skips terms already present (matched by raw text + row index).
- `normalize` only processes raw_terms with no lemma assigned.
- `generate` only processes lemmas without a card.
- `export` rebuilds the .apkg from current DB state every time.

This means you can ingest a newer, larger export later and only the *new* terms get LLM processing.
