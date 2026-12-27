"""Token counts for evidence budgets, taken from the reader model's own tokenizer when possible.

A provider that implements `count_tokens` (the Claude adapter calls the free token-count
endpoint) gives exact counts. Other providers fall back to an estimate from character
length, and the report says which method each run used. The count endpoint adds a few
tokens of message framing; the counter measures that overhead once and subtracts it.
"""

from __future__ import annotations

import math

from .providers.base import Provider, ProviderConfigError

DEFAULT_TOKENS_PER_CHAR = 0.25


class TokenCounter:
    """Counts evidence tokens exactly when the provider can, and by character estimate otherwise."""

    def __init__(self, provider: Provider) -> None:
        """Probes `provider` once to choose the method and measure the message-framing overhead."""
        self.provider = provider
        self.overhead = 0
        self.method = "estimate"
        self.exact_calls = 0
        self.fallbacks = 0  # exact counts that failed and used the estimate instead
        self._chars = 0
        self._tokens = 0
        self._cache: dict[str, int] = {}
        probe = self._raw("a")
        if probe is not None:
            self.method = "exact"
            self.overhead = max(0, probe - 1)

    def _raw(self, text: str) -> int | None:
        """Returns the provider's count, or None after a transient failure."""
        try:
            return self.provider.count_tokens(text)
        except ProviderConfigError:
            raise
        except Exception:  # noqa: BLE001 - any transient failure falls back to the estimate for this text
            return None

    @property
    def tokens_per_char(self) -> float:
        """Observed tokens per character from exact counts so far, or 0.25 before any."""
        return self._tokens / self._chars if self._chars else DEFAULT_TOKENS_PER_CHAR

    def estimate(self, text: str) -> int:
        """Estimates the token count from character length."""
        return math.ceil(len(text) * self.tokens_per_char)

    def count(self, text: str) -> int:
        """Returns the token count of `text`, exact when possible, cached per text."""
        if not text:
            return 0
        if text in self._cache:
            return self._cache[text]
        if self.method != "exact":
            return self.estimate(text)
        raw = self._raw(text)
        if raw is None:
            self.fallbacks += 1
            return self.estimate(text)
        self.exact_calls += 1
        n = max(0, raw - self.overhead)
        self._chars += len(text)
        self._tokens += n
        self._cache[text] = n
        return n
