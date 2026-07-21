# Dictionary History → Anki Pipeline

Turns a dictionary app's search history into a polished Anki deck. You export the words you looked up, and the pipeline cleans them, resolves them to canonical headwords, writes definitions and example sentences with an LLM, adds IPA pronunciations, and packages the result as a `.apkg`.

Runs fully locally against [Ollama](https://ollama.com) by default. Claude is available as an opt-in backend for higher-quality output.

---

## Table of contents

- [How it works](#how-it-works)
- [Install](#install)
- [Quick start](#quick-start)
- [The four stages](#the-four-stages)
- [Command reference](#command-reference)
- [Providers and models](#providers-and-models)
- [The cards](#the-cards)
- [Cleaning rules](#cleaning-rules)
- [Phonetics](#phonetics)
- [Database schema](#database-schema)
- [Re-running, resumability, and failure handling](#re-running-resumability-and-failure-handling)
- [Performance tuning](#performance-tuning)
- [Project layout](#project-layout)
- [Development](#development)
- [Troubleshooting](#troubleshooting)

---

## How it works

```
Excel/CSV
    │
    ▼
┌─────────┐   deterministic cleaning — sentences, URLs, numbers,
│ ingest  │   and junk are rejected here, before any LLM call
└─────────┘
    │
    ▼
 raw_terms ──────────────────────────────── every source row, append-only
    │
    ▼
┌───────────┐  ◄── LLM (batched, ~20 terms per call)
│ normalize │      typo correction · Turkish→English · junk detection
└───────────┘      then rapidfuzz merges near-duplicate canonicals
    │
    ▼
  lemmas ─────────────────────────────────── one row per canonical headword
    │
    ▼
┌──────────┐  ◄── LLM (one call per lemma)
│ generate │  ◄── CMUdict (free, offline, for phonetics)
└──────────┘      definition · senses · examples · IPA
    │
    ▼
  cards ──────────────────────────────────── JSON payload per lemma
    │
    ▼
┌────────┐
│ export │  genanki → deck.apkg
└────────┘
```

Everything lives in a single SQLite database, which is the source of truth between stages. That's what makes the pipeline resumable: kill it mid-run, fix something, run it again, and only unprocessed rows are touched.

The ordering is deliberate — **cleaning happens before the LLM sees anything**. A sentence someone pasted into their dictionary app would otherwise cost exactly as much as a real headword.

---

## Install

Requires Python 3.10+.

```bash
git clone <repo> && cd anki-card-generator
python -m venv .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
pip install -e .
```

For the default local backend you also need Ollama running with a model pulled:

```bash
ollama pull qwen2.5:14b-instruct   # see "Providers and models" for guidance
ollama list                        # confirm it's there
```

Optional extras:

```bash
pip install -e ".[dev]"            # pytest
pip install -e ".[anthropic]"      # the Claude backend
```

### Dependencies

| Package | Why |
|---|---|
| `click` | CLI |
| `pandas` + `openpyxl` | reading `.xlsx` / `.csv` exports |
| `requests` | Ollama HTTP client |
| `genanki` | writing `.apkg` files |
| `rapidfuzz` | fuzzy-merging near-duplicate canonicals |
| `cmudict` | offline pronunciation dictionary (~126k words) |
| `pydantic` | validating LLM responses against a schema |
| `tqdm` | progress bars |
| `anthropic` | optional — the Claude backend |

---

## Quick start

```bash
# All four stages, end to end
anki-pipeline run-all /path/to/History_Export.xlsx --output deck.apkg
```

Or stage by stage, which is worth doing the first time so you can inspect the results between steps:

```bash
anki-pipeline ingest /path/to/History_Export.xlsx
anki-pipeline status                    # check what the cleaning rules rejected
anki-pipeline normalize --workers 4
anki-pipeline generate --workers 4
anki-pipeline export --output deck.apkg --deck-name "Dictionary History"
```

Then in Anki: **File → Import** → select `deck.apkg`.

---

## The four stages

Every stage prints a JSON summary and records the same counts in the `runs` table. The outputs below are real, from a 13-row sample export.

### 1. `ingest`

Reads the first non-empty column of an `.xlsx`, `.xlsm`, or `.csv` file. Each row is normalised (whitespace collapsed, wrapping quotes/brackets peeled, trailing punctuation stripped) and then classified. Rejected rows are still inserted, flagged `skipped = 1` with a `skip_reason`, so the decision stays auditable and re-runs stay idempotent.

```json
{
  "inserted": 7,
  "skipped_duplicate": 0,
  "rejected": 6,
  "rejected_no_letters": 2,
  "rejected_sentence_like": 2,
  "rejected_single_char": 1,
  "rejected_url_or_email": 1,
  "total_seen": 13
}
```

`inserted` counts usable rows only. Nearly half this sample was junk — and none of it cost an LLM call.

### 2. `normalize`

Batches ~20 terms per LLM call and asks for a canonical English headword for each. The model fixes typos, resolves parenthetical glosses (`sowwie (sorry)` → `sorry`), translates non-English entries, and flags gibberish. Afterwards `rapidfuzz` merges near-duplicate canonicals the model didn't collapse itself.

```json
{
  "processed": 7,
  "skipped": 0,
  "new_lemmas": 5,
  "merged_to_existing": 0,
  "batch_failures": 0,
  "retried_individually": 0,
  "retry_recovered": 0,
  "failed_after_retry": 0
}
```

Seven usable terms collapsed into five lemmas — `arhaic`/`archaic` and a duplicate `empath` merged.

If a batch fails or comes back the wrong length, its terms are **automatically retried one at a time** rather than all 20 being discarded together. `retry_recovered` counts terms rescued that way.

### 3. `generate`

One LLM call per lemma — deliberately unbatched, so an individual failure is cheap to retry and `--workers` provides the parallelism.

Before each call, CMUdict is consulted for the pronunciation. On a hit, **no tokens are spent on IPA at all**. Only on a miss does the prompt ask the model for one.

```json
{
  "generated": 5,
  "failed": 0,
  "phonetic_from_cmudict": 5,
  "phonetic_from_llm": 0,
  "phonetic_missing": 0,
  "meanings_dropped_no_headword": 0
}
```

The response is validated against a Pydantic schema, then each meaning is checked to confirm its example sentence **actually uses the headword**. Meanings that only describe the word are dropped; if none survive, the lemma fails and is retried on a later run.

### 4. `export`

Builds the `.apkg` from current database state. Note GUIDs are derived from the canonical headword, so re-exporting **updates** existing notes in Anki rather than duplicating them.

```json
{
  "cards_added": 5,
  "cards_skipped_bad_json": 0,
  "cards_with_phonetic": 5,
  "output_path": "deck.apkg"
}
```

---

## Command reference

### Global

```
anki-pipeline [--db PATH] COMMAND [OPTIONS]
```

| Option | Default | Meaning |
|---|---|---|
| `--db` | `pipeline.db` | SQLite database path |

### Shared LLM options

Accepted by `normalize`, `generate`, and `run-all`:

| Option | Default | Meaning |
|---|---|---|
| `--provider` | `ollama` | `ollama` or `anthropic` |
| `--model` | per provider | `llama3.1:8b` / `claude-opus-4-8` |
| `--host` | `http://localhost:11434` | Ollama only; ignored otherwise |
| `--workers` | `4` | concurrent LLM requests |
| `--max-attempts` | `3` | give up on an item after this many failures |

### Per-command

| Command | Extra options |
|---|---|
| `ingest SOURCE` | — |
| `normalize` | `--batch-size` (default `20`) |
| `generate` | `--limit N` — cap how many lemmas to process |
| `export` | `--output` (default `deck.apkg`), `--deck-name` |
| `run-all SOURCE` | `--output`, `--deck-name` |
| `status` | — |

### `status`

Reports pipeline state, why rows were skipped, and where pronunciations came from:

```json
{
  "raw_terms_total": 13,
  "raw_terms_unprocessed": 0,
  "raw_terms_skipped": 6,
  "lemmas": 5,
  "cards": 5,
  "lemmas_pending_card": 0,
  "lemmas_failed": 0,
  "raw_terms_failed": 0,
  "skip_reasons": {
    "sentence_like": 2,
    "no_letters": 2,
    "url_or_email": 1,
    "single_char": 1
  },
  "phonetic_sources": {
    "cmudict": 5
  }
}
```

Run this after `ingest` to sanity-check that the cleaning heuristics aren't eating real words, and after `generate` to see CMUdict coverage.

---

## Providers and models

`--provider ollama` (the default) keeps everything on your machine. `--provider anthropic` sends headwords to the Claude API — better output, but it costs money and is no longer local.

You can mix them, which is often the best value: normalizing is mostly typo-fixing that a small local model handles fine, while definitions and example sentences are where model quality actually shows on the card.

```bash
anki-pipeline normalize --workers 4                     # local
anki-pipeline generate --provider anthropic --workers 8 # Claude
```

### Choosing a local model

Two things matter more than raw benchmark scores here:

1. **Reliable JSON.** Every malformed response fails validation, burns a retry, and eventually lands in `attempts`. Watch the `failed` and `batch_failures` counters.
2. **Multilingual ability**, if your history contains non-English entries. `normalize` translates them, and this is where small English-centric models struggle most.

Rough VRAM guidance at Q4_K_M quantization:

| Model | Weights | 16 GB card |
|---|---|---|
| `qwen2.5:7b-instruct` | ~4.7 GB | very comfortable |
| `mistral-nemo:12b` | ~7 GB | comfortable |
| `qwen2.5:14b-instruct` | ~9 GB | comfortable — good default |
| `gemma2:27b` | ~16 GB | won't fit with context |

Prompts here are small (20 terms per normalize batch, one word per generate call), so you don't need a large context window — leaving room for several parallel slots.

### Comparing models empirically

`--limit` and `status` give you a cheap A/B:

```bash
anki-pipeline --db /tmp/a.db ingest words.xlsx
anki-pipeline --db /tmp/a.db normalize --model qwen2.5:14b-instruct
anki-pipeline --db /tmp/a.db generate --model qwen2.5:14b-instruct --limit 30
anki-pipeline --db /tmp/a.db status
```

Compare `failed`, `batch_failures`, and `meanings_dropped_no_headword` across candidates — those are direct measurements of schema compliance and example quality.

### Using Claude

```bash
pip install -e ".[anthropic]"
export ANTHROPIC_API_KEY=...      # fish: set -x ANTHROPIC_API_KEY ...
anki-pipeline generate --provider anthropic --workers 8
```

This path uses the API's structured-output support, so responses are schema-valid by construction. Raise `--workers` well above the local default — the API handles far more concurrency than a single GPU.

---

## The cards

Each note has four fields: **Word**, **Phonetic**, **Definition**, **Meanings**.

**Front** — the headword, centred, with its IPA beneath:

```
              serendipity
           /ˌsɛrənˈdɪpɪti/
```

**Back** — adds the definition and a numbered list of senses. Each sense gets a part-of-speech chip and an example sentence with the headword bolded:

```
              serendipity
           /ˌsɛrənˈdɪpɪti/
─────────────────────────────────────
the occurrence of events by chance in
a happy or beneficial way

 1  NOUN  a fortunate accident
    Finding that cafe was pure
    serendipity.

 2  NOUN  the faculty of making such
          discoveries
    Her serendipity in the archive
    turned up a lost letter.
```

The stylesheet uses CSS custom properties with both a `.nightMode` block (Anki desktop, AnkiMobile) and a `prefers-color-scheme` query (AnkiDroid, web reviewers), plus a step-down for phone-width screens. The headword is centred; definitions and examples stay left-aligned, since centred prose is hard to track once it wraps.

If a word has no pronunciation from either source, the `{{#Phonetic}}` conditional section omits the whole line — no empty `//` artifact.

> **Importing:** the note type is `Dictionary History v2` with its own model ID. If you previously imported the older three-field version, delete that deck in Anki first, or you'll end up with two note types side by side.

---

## Cleaning rules

Applied at ingest, before any LLM call. Order matters — the first matching rule wins, so the reported reason is the most specific one.

| `skip_reason` | Rule |
|---|---|
| `empty` | nothing left after normalisation |
| `no_letters` | no alphabetic character at all — digits, emoji, punctuation |
| `single_char` | one character |
| `url_or_email` | URL, email address, or `@handle` |
| `too_long` | over 60 characters |
| `sentence_like` | 5+ tokens, **or** 4+ tokens with internal sentence punctuation or a comma |

The `sentence_like` threshold is the one worth understanding. Real lookups are overwhelmingly 1–4 tokens (`cut somebody some slack` is 4), while pasted prose is longer. Because normalisation has already stripped the trailing period by that point, token count — not punctuation — has to carry the check. The tradeoff is that long idioms like *kill two birds with one stone* get skipped; that's rare enough to accept in exchange for catching every five-word sentence.

Interior punctuation is deliberately preserved, so `sowwie (sorry)` survives intact for the LLM to resolve.

Two further filters run later:

- **`normalize`** flags gibberish the model judges to be junk (`llm_junk`) and entries that produce an empty canonical (`empty_canonical`).
- **`generate`** drops meanings whose example sentence doesn't use the headword, and fails the lemma outright if none do.

If `status` shows a skip reason firing more than you expect, the thresholds live in `src/anki_pipeline/clean.py`.

---

## Phonetics

Pronunciations come from **CMUdict** — roughly 126k English words, offline, free, no API call. Transcriptions are General American, rendered as broad IPA.

ARPAbet phonemes are mapped to IPA with two refinements:

- **Reduced vowels.** Unstressed `AH` becomes `ə` and unstressed `ER` becomes `ɚ`, matching how dictionaries actually write them.
- **Stress placement.** IPA stress marks belong before the syllable *onset*, not before the vowel, which requires knowing which consonant clusters can legally start an English syllable. So `instruct` → `ɪnˈstrʌkt` (`str` is a valid onset) but `serendipity` → `ˌsɛrənˈdɪpɪti` (`nd` isn't, so only `d` moves).

For multi-word phrases every token must resolve; a partial transcription is worse than none, since you can't tell which part is missing.

Words CMUdict doesn't know — slang, loanwords, most multi-word phrases — fall back to asking the LLM, recorded as `phonetic_source = 'llm'`. Words neither source covers get no phonetic line at all. `status` reports the split.

> **Note:** transcriptions are US English only. British/RP output would need a different source, since CMUdict, gruut, and similar offline dictionaries are all General American.

---

## Database schema

One SQLite file (`pipeline.db` by default) holds all state.

### `raw_terms`

Every row from every source file, append-only.

| Column | Notes |
|---|---|
| `id` | primary key |
| `source_file`, `row_index`, `raw_text` | `UNIQUE` together — this is what makes ingest idempotent |
| `ingested_at` | timestamp |
| `lemma_id` | set by `normalize`; `NULL` means unprocessed |
| `skipped`, `skip_reason` | set by cleaning or by the LLM's junk verdict |
| `attempts`, `last_error` | failure tracking |

### `lemmas`

One row per canonical headword. Many `raw_terms` can collapse into one lemma — that's where deduplication happens.

| Column | Notes |
|---|---|
| `id` | primary key |
| `canonical` | `UNIQUE`, lowercased English headword |
| `source_language` | language of the *original* entry (`en`, `tr`, …) |
| `phonetic`, `phonetic_source` | IPA and where it came from (`cmudict`, `llm`, or `NULL`) |
| `attempts`, `last_error` | failure tracking |

### `cards`

| Column | Notes |
|---|---|
| `lemma_id` | `UNIQUE` — one card per lemma |
| `content_json` | `{"definition": str, "meanings": [{"sense", "example"}]}` |
| `model` | which model generated it |

### `runs`

Audit log: stage, model, timestamps, status (`ok` / `error` / `cancelled`), and the JSON counts each stage reported.

### Migrations

New columns are added in place on startup via `PRAGMA table_info` plus `ALTER TABLE`, so an existing `pipeline.db` from an older version upgrades without losing data.

---

## Re-running, resumability, and failure handling

Every stage is idempotent:

| Stage | Skips work when |
|---|---|
| `ingest` | the row already exists (source file + row index + text) |
| `normalize` | the raw term already has a lemma, or is skipped |
| `generate` | the lemma already has a card |
| `export` | never — always rebuilds from current state |

So you can export a larger history file later and only the *new* terms cost LLM calls. A second run over unchanged input does nothing at all and makes zero LLM requests.

**Failures are tracked per item.** Each failure increments `attempts` and records `last_error`. Items are retried on subsequent runs until they hit `--max-attempts` (default 3), then dropped from the work query so one pathological entry can't stall the pipeline forever. `status` reports them as `lemmas_failed` / `raw_terms_failed`.

To retry an exhausted item after fixing something:

```sql
UPDATE lemmas SET attempts = 0 WHERE canonical = 'problem-word';
```

**Batch failures degrade gracefully.** If a normalize batch fails, its terms are re-queued individually rather than discarded as a group, so one unparseable entry doesn't take its neighbours down with it.

---

## Performance tuning

**Match `OLLAMA_NUM_PARALLEL` to `--workers`.** Without it, Ollama serialises the requests and you lose the concurrency entirely:

```bash
export OLLAMA_NUM_PARALLEL=4
anki-pipeline generate --workers 4
```

**Model residency.** The Ollama client sets `keep_alive: "5m"`, so the model stays in VRAM between requests. An earlier version used `keep_alive: 0`, which forced a full unload and reload on *every single call* — by far the largest cost in a run. If you're processing a very long list, raise it.

**Where the time goes.** `generate` dominates: one call per lemma, versus one call per 20 terms in `normalize`. If you're iterating, `--limit` caps it.

**Cheap wins:**
- Cleaning already removes junk before it costs anything — check `rejected` in the ingest output to see how much.
- CMUdict hits cost zero tokens. A high `phonetic_from_cmudict` ratio means you're barely paying for pronunciations.
- Raise `--workers` substantially (8–16) when using `--provider anthropic`.

---

## Project layout

```
src/anki_pipeline/
├── cli.py            Click commands, provider wiring
├── db.py             schema, connection, migrations, run audit log
├── ingest.py         stage 1
├── clean.py          deterministic cleaning rules (pure functions)
├── normalize.py      stage 2
├── generate.py       stage 3
├── export.py         stage 4 — genanki model, templates, CSS
├── llm.py            LLMClient protocol, AnthropicClient, make_client
├── ollama_client.py  Ollama HTTP client, lenient JSON parsing
├── schemas.py        Pydantic models shared by both providers
├── phonetics.py      ARPAbet→IPA via CMUdict
├── matching.py       finding the headword inside an example sentence
└── runner.py         shared thread-pool harness for the LLM stages
```

Two design notes worth knowing before changing things:

- **`runner.run_stage` enforces a threading discipline.** The `work_fn` (the LLM call) runs on a pool thread and must not touch the database; the `handle_fn` (the write) runs on the calling thread. SQLite connections aren't safe to share across threads.
- **Expected failures are typed.** `run_stage` catches only what you pass as `catch` (normally `LLMError`) and records it. Anything else propagates — a `TypeError` in our own code is a bug, not a data problem, and shouldn't be silently counted as a failed item.

---

## Development

```bash
pip install -e ".[dev]"
pytest
```

92 tests, no network or LLM required — `tests/conftest.py` provides a `FakeOllamaClient` driven either by a scripted list of responses or by a callable.

| File | Covers |
|---|---|
| `test_clean.py` | every cleaning rule, plus the keep-cases that must survive |
| `test_phonetics.py` | ARPAbet→IPA, stress placement, vowel reduction, unknown words |
| `test_runner.py` | concurrency, per-item failure isolation, exception propagation |
| `test_db.py` | fresh schema and in-place migration of an old database |
| `test_ingest.py` | column detection, idempotency, appending a larger export |
| `test_normalize.py` | lemma creation, fuzzy merge, per-item retry, attempt limits |
| `test_generate.py` | payload validation, example checking, phonetic sourcing |
| `test_export.py` | writes a real `.apkg`, unzips it, queries the inner SQLite |
| `test_ollama_client.py` | lenient JSON parsing — fences, preamble, nested braces, escapes |

---

## Troubleshooting

**`Error: listen tcp 127.0.0.1:11434: bind: address already in use`**
Ollama is already running, probably as a systemd service. You don't need `ollama serve` — check with `curl -s localhost:11434/api/tags`.

**`Model 'x' not found in Ollama`**
The health check ran before any work and found nothing pulled. `ollama pull <model>`, then `ollama list` to confirm.

**`sqlite3.OperationalError: unable to open database file`**
The `--db` path's parent directory doesn't exist. Create it first.

**Everything is being rejected at ingest**
Run `status` and read `skip_reasons`. If `sentence_like` dominates and your entries are genuinely long phrases, raise `MAX_TOKENS` in `clean.py`.

**High `failed` counts in generate**
Usually the model isn't following the JSON schema. Try a stronger model, or `--provider anthropic`, which enforces the schema at the API level. Inspect the specifics with:

```sql
SELECT canonical, last_error FROM lemmas WHERE attempts > 0;
```

**High `meanings_dropped_no_headword`**
The model is writing examples that describe the word instead of using it. That's a model-quality signal — a stronger model largely fixes it.

**Cards look wrong after import**
Most likely two note types coexisting. Delete the old `Dictionary History (Simple)` deck and note type in Anki, then re-import.
