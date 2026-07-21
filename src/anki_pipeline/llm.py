"""Provider abstraction: the stages talk to `LLMClient`, not to a vendor.

Two implementations:
  - `OllamaClient` (in ollama_client.py) — local, free, the default.
  - `AnthropicClient` — Claude, opt-in via `--provider anthropic`. Uses
    structured outputs so responses are schema-valid by construction.
"""

from __future__ import annotations

from typing import Any, Protocol, Type, runtime_checkable

from pydantic import BaseModel, ValidationError

from .ollama_client import LLMError, OllamaClient, OllamaError

__all__ = [
    "LLMClient",
    "LLMError",
    "OllamaError",
    "OllamaClient",
    "AnthropicClient",
    "make_client",
    "validate",
]

DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
DEFAULT_ANTHROPIC_MODEL = "claude-opus-4-8"


@runtime_checkable
class LLMClient(Protocol):
    model: str

    def generate_json(
        self,
        prompt: str,
        system: str | None = None,
        schema: Type[BaseModel] | None = None,
    ) -> dict[str, Any]: ...

    def health_check(self) -> None: ...


def validate(payload: dict[str, Any], schema: Type[BaseModel]) -> BaseModel:
    """Validate a provider response, re-raising as LLMError.

    Stages already treat LLMError as "this item failed, retry or skip it", so
    funnelling schema violations through the same type keeps their error
    handling uniform.
    """
    try:
        return schema.model_validate(payload)
    except ValidationError as exc:
        raise LLMError(f"Response did not match {schema.__name__}: {exc}") from exc


class AnthropicClient:
    """Claude backend using structured outputs.

    Notably absent: `temperature`. It returns a 400 on Opus 4.8 — behaviour is
    steered by the system prompt instead. Prompt caching is also intentionally
    not used: the system prompts here are a few hundred tokens, far below the
    4096-token minimum cacheable prefix for this model, so a `cache_control`
    breakpoint would never produce a hit.
    """

    def __init__(
        self,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        max_tokens: int = 8192,
        effort: str = "medium",
    ) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise LLMError(
                "The anthropic provider requires the SDK. "
                'Install it with: pip install "anki-pipeline[anthropic]"'
            ) from exc

        self._anthropic = anthropic
        # Zero-arg: resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an
        # `ant auth login` profile, in that order.
        self._client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort

    def generate_json(
        self,
        prompt: str,
        system: str | None = None,
        schema: Type[BaseModel] | None = None,
    ) -> dict[str, Any]:
        if schema is None:
            raise LLMError("AnthropicClient requires a schema for structured output")

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
            "output_format": schema,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system is not None:
            kwargs["system"] = system

        try:
            response = self._client.messages.parse(**kwargs)
        except self._anthropic.APIError as exc:
            raise LLMError(f"Anthropic request failed: {exc}") from exc

        if response.stop_reason == "refusal":
            raise LLMError(f"Anthropic refused the request: {response.stop_details}")

        parsed = response.parsed_output
        if parsed is None:
            raise LLMError(
                f"Anthropic returned no parsed output (stop_reason={response.stop_reason})"
            )
        return parsed.model_dump()

    def health_check(self) -> None:
        try:
            self._client.models.retrieve(self.model)
        except Exception as exc:
            raise LLMError(
                f"Cannot reach the Anthropic API for model {self.model!r}. "
                f"Is ANTHROPIC_API_KEY set (or `ant auth login` done)? ({exc})"
            ) from exc


def make_client(
    provider: str, model: str | None = None, host: str | None = None
) -> LLMClient:
    """Build the client for `provider`, defaulting the model per provider."""
    if provider == "ollama":
        return OllamaClient(
            model=model or DEFAULT_OLLAMA_MODEL,
            host=host or "http://localhost:11434",
        )
    if provider == "anthropic":
        return AnthropicClient(model=model or DEFAULT_ANTHROPIC_MODEL)
    raise ValueError(f"Unknown provider: {provider!r}")
