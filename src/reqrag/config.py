"""Configuration loaded from environment variables (and an optional ``.env`` file).

Only a handful of settings exist, so a tiny ``.env`` reader is used instead of adding a
dependency. Values already present in the process environment always win.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, str] = {
    "REQRAG_PROVIDER": "heuristic",
    "REQRAG_EMBEDDER": "hashing",
    "REQRAG_ST_MODEL": "sentence-transformers/all-MiniLM-L6-v2",
    "REQRAG_INDEX_DIR": ".reqrag",
    "REQRAG_OCR_LANG": "eng",
    "REQRAG_OCR_DPI": "300",
    "OLLAMA_HOST": "http://localhost:11434",
    "OLLAMA_MODEL": "llama3.1:8b",
    "ANTHROPIC_MODEL": "claude-opus-5-5",
    "ANTHROPIC_EFFORT": "medium",
    "REQRAG_MAX_TOKENS": "32000",
}

_dotenv_loaded = False


def load_dotenv(path: str | Path = ".env") -> None:
    """Load ``KEY=VALUE`` lines from ``path`` into ``os.environ`` without overriding."""
    global _dotenv_loaded
    _dotenv_loaded = True
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ and value:
            os.environ[key] = value
    logger.debug("Loaded settings from %s", env_path)


def get_setting(name: str, default: str | None = None) -> str | None:
    """Return an environment setting, falling back to the documented default."""
    if not _dotenv_loaded:
        load_dotenv()
    value = os.environ.get(name)
    if value:
        return value
    if default is not None:
        return default
    return DEFAULTS.get(name)


def get_int(name: str) -> int:
    value = get_setting(name)
    try:
        return int(value) if value is not None else 0
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {value!r}") from exc
