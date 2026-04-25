"""Tests for the loose JSON parser in ollama_client.

This is the highest-risk piece of code in the project — local LLMs produce
all manner of slightly-broken output, and we need to recover gracefully.
"""

from __future__ import annotations

import pytest

from anki_pipeline.ollama_client import OllamaError, _parse_json_loose


def test_parses_clean_json():
    assert _parse_json_loose('{"a": 1}') == {"a": 1}


def test_parses_with_whitespace():
    assert _parse_json_loose('   \n  {"a": 1}\n  ') == {"a": 1}


def test_strips_markdown_fences():
    raw = '```json\n{"a": 1}\n```'
    assert _parse_json_loose(raw) == {"a": 1}


def test_strips_markdown_fences_no_lang():
    raw = '```\n{"a": 1}\n```'
    assert _parse_json_loose(raw) == {"a": 1}


def test_finds_json_after_preamble():
    raw = 'Sure, here is the JSON:\n{"a": 1, "b": [2, 3]}'
    assert _parse_json_loose(raw) == {"a": 1, "b": [2, 3]}


def test_handles_nested_braces():
    raw = 'preamble {"outer": {"inner": {"x": 1}}} trailing'
    assert _parse_json_loose(raw) == {"outer": {"inner": {"x": 1}}}


def test_handles_braces_inside_strings():
    raw = '{"text": "a } brace { inside"}'
    assert _parse_json_loose(raw) == {"text": "a } brace { inside"}


def test_handles_escaped_quotes():
    raw = r'{"text": "she said \"hi\""}'
    assert _parse_json_loose(raw) == {"text": 'she said "hi"'}


def test_raises_on_no_json():
    with pytest.raises(OllamaError):
        _parse_json_loose("there is no json here")


def test_raises_on_unterminated():
    with pytest.raises(OllamaError):
        _parse_json_loose('{"a": 1, "b":')
