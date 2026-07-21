"""Thin Ollama HTTP client.

Uses Ollama's /api/chat endpoint with `format: "json"` for structured
output. Falls back to regex-based JSON extraction if the model adds preamble.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

import requests

class LLMError(RuntimeError):
    """Any provider-level failure a stage should treat as 'this item failed'."""


class OllamaError(LLMError):
    """Kept as a distinct type so `except OllamaError` call sites still work."""


@dataclass
class OllamaClient:
    """Minimal Ollama client.

    Defaults assume local Ollama on the standard port. Pass a different
    `host` for a remote/LAN instance.
    """

    model: str
    host: str = "http://localhost:11434"
    timeout: int = 120
    # Low temperature for normalize/generate — we want deterministic-ish output.
    temperature: float = 0.2
    max_retries: int = 3
    # How long Ollama keeps the model resident in VRAM after a request.
    # This does NOT affect request statelessness (/api/chat is stateless either
    # way) — it only controls model residency. The previous value of 0 forced a
    # full unload/reload per request, which dominated wall-clock time.
    keep_alive: str = "5m"

    def generate_json(
        self,
        prompt: str,
        system: str | None = None,
        schema: Any = None,
    ) -> dict[str, Any]:
        """Call /api/chat with format=json and parse the result.

        Retries on network errors and JSON parse failures (the latter happens
        when small models produce slightly malformed output).

        `schema` is accepted for interface parity with AnthropicClient but is
        not sent to Ollama — small models follow a prompt-described shape more
        reliably than a JSON-Schema constraint. Callers validate the result.
        """
        messages: list[dict[str, str]] = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "format": "json",
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": self.temperature},
        }

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(
                    f"{self.host}/api/chat",
                    json=payload,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                raw = resp.json().get("message", {}).get("content", "")
                return _parse_json_loose(raw)
            except (requests.RequestException, json.JSONDecodeError, OllamaError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * attempt)  # gentle backoff
                continue
        raise OllamaError(
            f"Ollama failed after {self.max_retries} attempts: {last_err}"
        )

    def health_check(self) -> None:
        """Confirm Ollama is reachable and the model is available."""
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=5)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.host}. Is it running? ({exc})"
            ) from exc
        models = {m["name"] for m in resp.json().get("models", [])}
        # Ollama tags include the version (e.g. "llama3.1:8b"); allow either form.
        if self.model not in models and not any(m.startswith(self.model) for m in models):
            raise OllamaError(
                f"Model '{self.model}' not found in Ollama. "
                f"Available: {sorted(models)}. Run: ollama pull {self.model}"
            )


def _parse_json_loose(raw: str) -> dict[str, Any]:
    """Try strict JSON first, then a fenced/object-extraction fallback."""
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Strip markdown fences if present
    fenced = re.match(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    # Find first {...} block. Python re doesn't support recursive patterns,
    # so we do a simple brace counter.
    start = raw.find("{")
    if start == -1:
        raise OllamaError(f"No JSON object found in model output: {raw[:200]!r}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(raw)):
        ch = raw[i]
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = raw[start : i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError as exc:
                    raise OllamaError(
                        f"Found JSON-like block but couldn't parse: {exc}"
                    ) from exc
    raise OllamaError(f"Unterminated JSON object in model output: {raw[:200]!r}")
