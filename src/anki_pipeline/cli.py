"""Command-line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from . import db, export as export_mod, generate as generate_mod, ingest as ingest_mod
from . import normalize as normalize_mod
from .llm import LLMClient, LLMError, make_client

PROVIDERS = ["ollama", "anthropic"]


def _open_db(db_path: str) -> "db.sqlite3.Connection":
    conn = db.connect(db_path)
    db.init_schema(conn)
    return conn


def _client(provider: str, model: str | None, host: str) -> LLMClient:
    """Build and health-check a client, exiting cleanly on misconfiguration."""
    try:
        client = make_client(provider, model=model, host=host)
        client.health_check()
    except (LLMError, ValueError) as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(1)
    return client


def llm_options(f):
    """Shared provider/model/host/workers options for the LLM-backed stages."""
    f = click.option(
        "--max-attempts",
        default=3,
        show_default=True,
        type=int,
        help="Give up on an item after this many failed attempts.",
    )(f)
    f = click.option(
        "--workers",
        default=4,
        show_default=True,
        type=int,
        help="Concurrent LLM requests (for Ollama, set OLLAMA_NUM_PARALLEL to match).",
    )(f)
    f = click.option(
        "--host",
        default="http://localhost:11434",
        show_default=True,
        help="Ollama host (ignored for other providers).",
    )(f)
    f = click.option(
        "--model",
        default=None,
        help="Model id. Defaults per provider: llama3.1:8b / claude-opus-4-8.",
    )(f)
    f = click.option(
        "--provider",
        type=click.Choice(PROVIDERS),
        default="ollama",
        show_default=True,
        help="Which LLM backend to use.",
    )(f)
    return f


@click.group()
@click.option(
    "--db",
    "db_path",
    default="pipeline.db",
    show_default=True,
    help="SQLite database path.",
)
@click.pass_context
def main(ctx: click.Context, db_path: str) -> None:
    """Dictionary history -> Anki cards via a local or hosted LLM."""
    ctx.ensure_object(dict)
    ctx.obj["db_path"] = db_path


@main.command()
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.pass_context
def ingest(ctx: click.Context, source: Path) -> None:
    """Load an xlsx/csv export into SQLite."""
    conn = _open_db(ctx.obj["db_path"])
    counts = ingest_mod.ingest(conn, source)
    click.echo(json.dumps(counts, indent=2))


@main.command()
@llm_options
@click.option("--batch-size", default=20, show_default=True, type=int)
@click.pass_context
def normalize(
    ctx: click.Context,
    provider: str,
    model: str | None,
    host: str,
    workers: int,
    max_attempts: int,
    batch_size: int,
) -> None:
    """Canonicalize raw terms into lemmas using the LLM."""
    conn = _open_db(ctx.obj["db_path"])
    client = _client(provider, model, host)
    counts = normalize_mod.normalize(
        conn,
        client,
        batch_size=batch_size,
        workers=workers,
        max_attempts=max_attempts,
    )
    click.echo(json.dumps(counts, indent=2))


@main.command()
@llm_options
@click.option("--limit", type=int, default=None, help="Cap how many lemmas to process.")
@click.pass_context
def generate(
    ctx: click.Context,
    provider: str,
    model: str | None,
    host: str,
    workers: int,
    max_attempts: int,
    limit: int | None,
) -> None:
    """Generate card content (definition, meanings, phonetics) for each lemma."""
    conn = _open_db(ctx.obj["db_path"])
    client = _client(provider, model, host)
    counts = generate_mod.generate(
        conn, client, limit=limit, workers=workers, max_attempts=max_attempts
    )
    click.echo(json.dumps(counts, indent=2))


@main.command()
@click.option(
    "--output",
    "output_path",
    default="deck.apkg",
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
)
@click.option("--deck-name", default="Dictionary History", show_default=True)
@click.pass_context
def export(ctx: click.Context, output_path: Path, deck_name: str) -> None:
    """Export all generated cards to a .apkg deck."""
    conn = _open_db(ctx.obj["db_path"])
    counts = export_mod.export(conn, output_path, deck_name=deck_name)
    click.echo(json.dumps(counts, indent=2))


@main.command(name="run-all")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@llm_options
@click.option(
    "--output",
    "output_path",
    default="deck.apkg",
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
)
@click.option("--deck-name", default="Dictionary History", show_default=True)
@click.pass_context
def run_all(
    ctx: click.Context,
    source: Path,
    provider: str,
    model: str | None,
    host: str,
    workers: int,
    max_attempts: int,
    output_path: Path,
    deck_name: str,
) -> None:
    """Run all four stages end-to-end."""
    conn = _open_db(ctx.obj["db_path"])
    client = _client(provider, model, host)

    click.echo("=== ingest ===")
    click.echo(json.dumps(ingest_mod.ingest(conn, source), indent=2))
    click.echo("=== normalize ===")
    click.echo(
        json.dumps(
            normalize_mod.normalize(
                conn, client, workers=workers, max_attempts=max_attempts
            ),
            indent=2,
        )
    )
    click.echo("=== generate ===")
    click.echo(
        json.dumps(
            generate_mod.generate(
                conn, client, workers=workers, max_attempts=max_attempts
            ),
            indent=2,
        )
    )
    click.echo("=== export ===")
    click.echo(json.dumps(export_mod.export(conn, output_path, deck_name), indent=2))


@main.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show pipeline state counts."""
    conn = _open_db(ctx.obj["db_path"])

    def scalar(sql: str) -> int:
        return conn.execute(sql).fetchone()[0]

    rows = {
        "raw_terms_total": scalar("SELECT COUNT(*) FROM raw_terms"),
        "raw_terms_unprocessed": scalar(
            "SELECT COUNT(*) FROM raw_terms WHERE lemma_id IS NULL AND skipped = 0"
        ),
        "raw_terms_skipped": scalar("SELECT COUNT(*) FROM raw_terms WHERE skipped = 1"),
        "lemmas": scalar("SELECT COUNT(*) FROM lemmas"),
        "cards": scalar("SELECT COUNT(*) FROM cards"),
        "lemmas_pending_card": scalar(
            "SELECT COUNT(*) FROM lemmas l "
            "LEFT JOIN cards c ON c.lemma_id = l.id WHERE c.id IS NULL"
        ),
        "lemmas_failed": scalar("SELECT COUNT(*) FROM lemmas WHERE attempts > 0"),
        "raw_terms_failed": scalar("SELECT COUNT(*) FROM raw_terms WHERE attempts > 0"),
    }

    # Why things were skipped — surfaces a mis-tuned cleaning heuristic.
    rows["skip_reasons"] = {
        r["skip_reason"]: r["n"]
        for r in conn.execute(
            "SELECT skip_reason, COUNT(*) AS n FROM raw_terms "
            "WHERE skipped = 1 GROUP BY skip_reason ORDER BY n DESC"
        ).fetchall()
    }
    rows["phonetic_sources"] = {
        (r["phonetic_source"] or "none"): r["n"]
        for r in conn.execute(
            "SELECT phonetic_source, COUNT(*) AS n FROM lemmas "
            "GROUP BY phonetic_source ORDER BY n DESC"
        ).fetchall()
    }

    click.echo(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
