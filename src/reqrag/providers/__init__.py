"""Requirement providers: heuristic (offline default), ollama (local LLM), anthropic (Claude)."""

from __future__ import annotations

from ..config import get_setting
from .base import LLMProvider, ProviderError, assign_ids
from .heuristic import HeuristicProvider

PROVIDERS = ("heuristic", "ollama", "anthropic")

__all__ = [
    "PROVIDERS",
    "HeuristicProvider",
    "LLMProvider",
    "ProviderError",
    "assign_ids",
    "get_provider",
]


def get_provider(name: str | None = None, **kwargs) -> LLMProvider:
    """Build a provider from ``name`` or ``$REQRAG_PROVIDER`` (default: heuristic)."""
    choice = (name or get_setting("REQRAG_PROVIDER") or "heuristic").lower()
    if choice == "heuristic":
        return HeuristicProvider()
    if choice == "ollama":
        from .ollama_provider import OllamaProvider

        return OllamaProvider(**kwargs)
    if choice in {"anthropic", "claude"}:
        from .anthropic_provider import AnthropicProvider

        return AnthropicProvider(**kwargs)
    raise ValueError(f"Unknown provider {name!r}; choose one of {', '.join(PROVIDERS)}")
