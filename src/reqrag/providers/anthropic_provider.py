"""Anthropic provider: Claude via the official ``anthropic`` Python SDK.

Install with ``pip install -e ".[anthropic]"`` and set ``ANTHROPIC_API_KEY``.

Request design (following the SDK documentation):

* Structured outputs: ``output_format=DraftRequirementSet`` lets the SDK send the Pydantic
  schema and return a validated object as ``parsed_output``.
* Streaming: ``client.beta.messages.stream(...)`` with ``get_final_message()``, which the
  docs recommend for large ``max_tokens`` (non-streaming calls that may run long are refused).
* Adaptive thinking (``thinking={"type": "adaptive"}``), with depth set by
  ``output_config={"effort": ...}``.
* Server-side refusal fallbacks: beta ``server-side-fallback-2026-07-01`` with
  ``fallbacks="default"``, so a safety-classifier decline is retried on the model Anthropic
  recommends instead of failing the run.
* No assistant prefill and no forced ``tool_choice``; ``refusal`` and ``max_tokens`` stop
  reasons raise clear errors.

Tests use a fake client; nothing in this repository was sent to the real API.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from ..chunking import Chunk
from ..config import get_int, get_setting
from ..schema import DraftRequirementSet, RequirementSet, RunMetadata
from .base import (
    SYSTEM_PROMPT,
    ProviderError,
    assign_ids,
    build_user_prompt,
    drafts_to_requirements,
)

logger = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider:
    name = "anthropic"
    needs_full_context = False

    def __init__(
        self,
        model: str | None = None,
        client: Any | None = None,
        effort: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.model = model or get_setting("ANTHROPIC_MODEL")
        self.effort = effort or get_setting("ANTHROPIC_EFFORT")
        self.max_tokens = max_tokens or get_int("REQRAG_MAX_TOKENS")
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise ProviderError(
                    "The anthropic provider needs the [anthropic] extra: "
                    "pip install -e '.[anthropic]'"
                ) from exc
            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self._client = client

    def request_kwargs(self, context_chunks: Sequence[Chunk], instructions: str) -> dict:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": SYSTEM_PROMPT,
            "messages": [
                {"role": "user", "content": build_user_prompt(context_chunks, instructions)}
            ],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
            "output_format": DraftRequirementSet,
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }

    def generate_requirements(
        self, context_chunks: Sequence[Chunk], instructions: str = ""
    ) -> RequirementSet:
        kwargs = self.request_kwargs(context_chunks, instructions)
        with self._client.beta.messages.stream(**kwargs) as stream:
            message = stream.get_final_message()

        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise ProviderError(
                f"Claude declined the request (category: {category or 'unspecified'}), "
                "including any server-side fallback. Try the heuristic or ollama provider."
            )
        if message.stop_reason == "max_tokens":
            raise ProviderError(
                f"Output was truncated at max_tokens={self.max_tokens}. Raise "
                "REQRAG_MAX_TOKENS or send fewer chunks per call (lower --top-k)."
            )
        drafts = getattr(message, "parsed_output", None)
        if drafts is None:
            raise ProviderError(
                f"No structured output returned (stop_reason={message.stop_reason})"
            )

        served_by = getattr(message, "model", self.model)
        iterations = getattr(getattr(message, "usage", None), "iterations", None) or []
        notes = []
        if any(getattr(item, "type", "") == "fallback_message" for item in iterations):
            notes.append(f"served by fallback model {served_by}")
        requirements, conversion_notes = drafts_to_requirements(drafts, context_chunks)
        return RequirementSet(
            requirements=assign_ids(requirements),
            metadata=RunMetadata(
                provider=self.name, model=served_by, notes=notes + conversion_notes
            ),
        )
