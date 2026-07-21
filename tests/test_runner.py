"""Tests for the shared concurrency harness."""

from __future__ import annotations

import pytest

from anki_pipeline.ollama_client import LLMError
from anki_pipeline.runner import run_stage


def test_run_stage_empty_input():
    result = run_stage([], lambda i: i, lambda i, r: None, quiet=True)
    assert (result.ok, result.failed, result.failures) == (0, 0, [])


def test_run_stage_handles_all_items():
    seen: dict[int, int] = {}
    result = run_stage(
        [1, 2, 3],
        lambda i: i * 10,
        lambda i, r: seen.__setitem__(i, r),
        workers=2,
        quiet=True,
    )
    assert result.ok == 3
    assert result.failed == 0
    assert seen == {1: 10, 2: 20, 3: 30}


def test_run_stage_one_failure_does_not_abort_the_rest():
    seen = []

    def work(i: int) -> int:
        if i == 2:
            raise LLMError("boom")
        return i

    result = run_stage(
        [1, 2, 3],
        work,
        lambda i, r: seen.append(r),
        workers=2,
        catch=(LLMError,),
        quiet=True,
    )
    assert result.ok == 2
    assert result.failed == 1
    assert sorted(seen) == [1, 3]

    (item, exc) = result.failures[0]
    assert item == 2
    assert isinstance(exc, LLMError)


def test_run_stage_propagates_unexpected_exceptions():
    """A bug in our own code must surface, not be swallowed as a data problem."""

    def work(i: int):
        raise TypeError("programmer error")

    with pytest.raises(TypeError):
        run_stage(
            [1],
            work,
            lambda i, r: None,
            catch=(LLMError,),
            quiet=True,
        )
