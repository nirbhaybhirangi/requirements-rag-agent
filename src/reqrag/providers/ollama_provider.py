"""Ollama provider: a local LLM through Ollama's /api/chat with JSON-schema output.

Requires a running Ollama server (https://ollama.com) with the model pulled, e.g.
``ollama pull llama3.1:8b``. Nothing here was run against a live Ollama in this repo;
the request/response handling is tested with ``httpx.MockTransport``.
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Sequence

import httpx
from pydantic import ValidationError

from ..chunking import Chunk
from ..config import get_setting
from ..schema import DraftRequirementSet, RequirementSet, RunMetadata
from .base import (
    SYSTEM_PROMPT,
    ProviderError,
    assign_ids,
    build_user_prompt,
    drafts_to_requirements,
)

logger = logging.getLogger(__name__)


def inline_refs(schema: dict) -> dict:
    """Inline ``$ref``/``$defs`` so grammar-constrained decoders get a flat schema."""
    defs = schema.get("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                return resolve(copy.deepcopy(defs[name]))
            return {k: resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve(schema)


class OllamaProvider:
    name = "ollama"
    needs_full_context = False

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 600.0,
    ) -> None:
        self.model = model or get_setting("OLLAMA_MODEL")
        self.host = (host or get_setting("OLLAMA_HOST") or "").rstrip("/")
        self._client = client or httpx.Client(timeout=timeout)

    def generate_requirements(
        self, context_chunks: Sequence[Chunk], instructions: str = ""
    ) -> RequirementSet:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(context_chunks, instructions)},
            ],
            "format": inline_refs(DraftRequirementSet.model_json_schema()),
            "stream": False,
            "options": {"temperature": 0},
        }
        url = f"{self.host}/api/chat"
        try:
            response = self._client.post(url, json=payload)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise ProviderError(
                f"Cannot reach Ollama at {self.host}. Start it with `ollama serve` "
                f"and pull the model with `ollama pull {self.model}`."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        content = (response.json().get("message") or {}).get("content", "")
        try:
            drafts = DraftRequirementSet.model_validate_json(content)
        except (ValidationError, json.JSONDecodeError) as exc:
            raise ProviderError(f"Ollama output did not match the schema: {exc}") from exc
        requirements, notes = drafts_to_requirements(drafts, context_chunks)
        return RequirementSet(
            requirements=assign_ids(requirements),
            metadata=RunMetadata(provider=self.name, model=self.model, notes=notes),
        )
