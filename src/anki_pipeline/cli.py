"""Command-line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from . import db, export as export_mod, generate as generate_mod, ingest as ingest_mod
from . import normalize as normalize_mod
from .ollama_client import OllamaClient, OllamaError


def _open_db(db_path: str) -> "db.sqlite3.Connection":
    conn = db.connect(db_path)
    db.init_schema(conn)
    return conn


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
    """Dictionary history -> Anki cards via local LLM."""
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
@click.option("--model", default="llama3.1:8b", show_default=True)
@click.option("--host", default="http://localhost:11434", show_default=True)
@click.option("--batch-size", default=20, show_default=True, type=int)
@click.option("--workers", default=1, show_default=True, type=int, help="Concurrent LLM requests (set OLLAMA_NUM_PARALLEL to match).")
@click.pass_context
def normalize(ctx: click.Context, model: str, host: str, batch_size: int, workers: int) -> None:
    """Canonicalize raw terms into lemmas using the LLM."""
    conn = _open_db(ctx.obj["db_path"])
    client = OllamaClient(model=model, host=host)
    try:
        client.health_check()
    except OllamaError as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(1)
    counts = normalize_mod.normalize(conn, client, batch_size=batch_size, workers=workers)
    click.echo(json.dumps(counts, indent=2))


@main.command()
@click.option("--model", default="llama3.1:8b", show_default=True)
@click.option("--host", default="http://localhost:11434", show_default=True)
@click.option("--limit", type=int, default=None, help="Cap how many lemmas to process.")
@click.option("--workers", default=1, show_default=True, type=int, help="Concurrent LLM requests (set OLLAMA_NUM_PARALLEL to match).")
@click.pass_context
def generate(ctx: click.Context, model: str, host: str, limit: int | None, workers: int) -> None:
    """Generate card content (definition + meanings) for each lemma."""
    conn = _open_db(ctx.obj["db_path"])
    client = OllamaClient(model=model, host=host)
    try:
        client.health_check()
    except OllamaError as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(1)
    counts = generate_mod.generate(conn, client, limit=limit, workers=workers)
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
@click.option("--model", default="llama3.1:8b", show_default=True)
@click.option("--host", default="http://localhost:11434", show_default=True)
@click.option("--workers", default=1, show_default=True, type=int, help="Concurrent LLM requests (set OLLAMA_NUM_PARALLEL to match).")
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
    model: str,
    host: str,
    workers: int,
    output_path: Path,
    deck_name: str,
) -> None:
    """Run all four stages end-to-end."""
    conn = _open_db(ctx.obj["db_path"])
    client = OllamaClient(model=model, host=host)
    try:
        client.health_check()
    except OllamaError as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(1)

    click.echo("=== ingest ===")
    click.echo(json.dumps(ingest_mod.ingest(conn, source), indent=2))
    click.echo("=== normalize ===")
    click.echo(json.dumps(normalize_mod.normalize(conn, client, workers=workers), indent=2))
    click.echo("=== generate ===")
    click.echo(json.dumps(generate_mod.generate(conn, client, workers=workers), indent=2))
    click.echo("=== export ===")
    click.echo(json.dumps(export_mod.export(conn, output_path, deck_name), indent=2))


@main.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show pipeline state counts."""
    conn = _open_db(ctx.obj["db_path"])
    rows = {
        "raw_terms_total": conn.execute("SELECT COUNT(*) FROM raw_terms").fetchone()[0],
        "raw_terms_unprocessed": conn.execute(
            "SELECT COUNT(*) FROM raw_terms WHERE lemma_id IS NULL AND skipped = 0"
        ).fetchone()[0],
        "raw_terms_skipped": conn.execute(
            "SELECT COUNT(*) FROM raw_terms WHERE skipped = 1"
        ).fetchone()[0],
        "lemmas": conn.execute("SELECT COUNT(*) FROM lemmas").fetchone()[0],
        "cards": conn.execute("SELECT COUNT(*) FROM cards").fetchone()[0],
        "lemmas_pending_card": conn.execute(
            "SELECT COUNT(*) FROM lemmas l "
            "LEFT JOIN cards c ON c.lemma_id = l.id WHERE c.id IS NULL"
        ).fetchone()[0],
    }
    click.echo(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
