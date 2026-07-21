"""Shared concurrency harness for the LLM-backed pipeline stages.

`normalize` and `generate` both need the same thing: fan work out to a thread
pool, show a progress bar, write results back on the main thread, and keep
going when an individual item fails. This module owns that loop so the stages
only describe *what* work to do.

The main-thread write discipline is deliberate: sqlite3 connections are not
safe to share across threads, so `work_fn` (the LLM call) runs on the pool and
`handle_fn` (the DB write) runs on the consuming thread.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from tqdm import tqdm


@dataclass
class StageResult:
    ok: int = 0
    failed: int = 0
    # (item, exception) for each failure, so callers can retry or record them.
    failures: list[tuple[Any, BaseException]] = field(default_factory=list)


def run_stage(
    items: Sequence[Any],
    work_fn: Callable[[Any], Any],
    handle_fn: Callable[[Any, Any], None],
    *,
    workers: int = 1,
    desc: str = "",
    catch: tuple[type[BaseException], ...] = (Exception,),
    quiet: bool = False,
) -> StageResult:
    """Run `work_fn` over `items` concurrently, then `handle_fn` on the results.

    `work_fn(item) -> result` runs on a pool thread and must not touch the DB.
    `handle_fn(item, result)` runs on the calling thread and may write.

    Exceptions from `work_fn` matching `catch` are recorded in the result
    rather than raised, so one bad item never aborts the batch. Anything else
    propagates — a TypeError in our own code is a bug, not a data problem.
    """
    result = StageResult()
    if not items:
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work_fn, item): item for item in items}
        stream: Iterable = as_completed(futures)
        if not quiet:
            stream = tqdm(stream, total=len(futures), desc=desc)

        for future in stream:
            item = futures[future]
            try:
                payload = future.result()
            except catch as exc:
                result.failed += 1
                result.failures.append((item, exc))
                _warn(f"[warn] {desc}: {exc}", quiet)
                continue
            handle_fn(item, payload)
            result.ok += 1

    return result


def _warn(message: str, quiet: bool) -> None:
    # tqdm.write keeps the message from colliding with the progress bar.
    if not quiet:
        tqdm.write(message)
