"""Shared test helpers: a fake Ollama client driven by a script of responses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FakeOllamaClient:
    """Records prompts and returns canned responses in order.

    Pass `responses` as a list — each call to generate_json pops the next one.
    Pass `responder` for a callable that gets the prompt and returns a dict.
    """

    model: str = "fake-model"
    host: str = "http://fake"
    responses: list[Any] = field(default_factory=list)
    responder: Any = None
    calls: list[dict] = field(default_factory=list)

    def health_check(self) -> None:
        return None

    def generate_json(
        self, prompt: str, system: str | None = None, schema: Any = None
    ) -> dict:
        self.calls.append({"prompt": prompt, "system": system, "schema": schema})
        if self.responder is not None:
            return self.responder(prompt, system)
        if not self.responses:
            raise AssertionError("FakeOllamaClient ran out of responses")
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt
