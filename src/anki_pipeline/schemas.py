"""Pydantic models for LLM payloads, shared by both providers.

These serve double duty:
  - Anthropic uses them directly as `output_format`, so the API guarantees a
    schema-valid response and no parsing fallback is needed.
  - Ollama has no such guarantee, so the stage validates the loosely-parsed
    dict against the same model. Either way the stages see one shape.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class NormalizeEntry(BaseModel):
    """One raw term resolved to a canonical English headword."""

    raw: str
    canonical: str
    # Language of the ORIGINAL entry ('en', 'tr', ...), not of the canonical.
    language: str = ""
    skip: bool = False


class NormalizeResult(BaseModel):
    results: list[NormalizeEntry]


class Meaning(BaseModel):
    sense: str
    example: str
    # Where this sense actually gets used — register, typical collocations, the
    # situations it belongs to. Defaulted rather than required: a small local
    # model that omits it should lose the note, not fail the whole lemma.
    context: str = ""


class CardPayload(BaseModel):
    definition: str
    meanings: list[Meaning] = Field(min_length=1)


class CardPayloadWithIPA(CardPayload):
    """Requested only when cmudict has no pronunciation for the headword."""

    ipa: str = ""
