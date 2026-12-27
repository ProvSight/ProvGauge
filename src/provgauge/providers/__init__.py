"""Model adapters and the factory the CLI uses to build them."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .base import GenerationResult, Message, Provider, ProviderConfigError

PROVIDER_KINDS = ("openai-compat", "anthropic", "mock")


def make_provider(
    kind: str,
    *,
    model: str | None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    effort: str | None = None,
    max_tokens: int | None = None,
    max_tokens_param: str = "max_tokens",
    temperature: float | None = None,
    timeout: float | None = None,
    mock_knowledge: str | Path | None = None,
) -> Provider:
    """Builds the adapter for `kind`, reading the API key from the variable `api_key_env` names.

    Raises:
        ProviderConfigError: for an unknown kind or a missing required setting.
    """
    api_key = os.environ.get(api_key_env) if api_key_env else None
    if kind == "openai-compat":
        if not model or not base_url:
            raise ProviderConfigError("openai-compat needs --model and --base-url")
        from .openai_compat import OpenAICompatProvider

        return OpenAICompatProvider(
            model=model,
            base_url=base_url,
            api_key=api_key,
            max_tokens=max_tokens or 1024,
            max_tokens_param=max_tokens_param,
            temperature=temperature,
            timeout=timeout or 120.0,
        )
    if kind == "anthropic":
        from .anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            model=model or "claude-opus-5-5", max_tokens=max_tokens or 4096, effort=effort, api_key=api_key
        )
    if kind == "mock":
        from .mock import MockProvider

        knowledge = json.loads(Path(mock_knowledge).read_text()) if mock_knowledge else {}
        return MockProvider(knowledge=knowledge, model=model or "mock-1")
    raise ProviderConfigError(f"unknown provider {kind!r}; choose from {', '.join(PROVIDER_KINDS)}")


__all__ = [
    "PROVIDER_KINDS",
    "GenerationResult",
    "Message",
    "Provider",
    "ProviderConfigError",
    "make_provider",
]
