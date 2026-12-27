"""Adapter for Claude models through the official Anthropic SDK.

The adapter sends no `thinking` field (current models run adaptive thinking by
default) and no sampling parameters. `effort` is optional: set it to match the
production configuration, because effort changes how many questions the model
answers correctly and therefore changes the measurement.

The adapter does not enable server-side model fallbacks. A fallback would let a
different model answer some questions, so the report would describe a model
mix instead of the model under test. A refusal is recorded as an error.
"""

from __future__ import annotations

import time
from typing import Any

from .base import GenerationResult, Message, Provider, ProviderConfigError, record_call


class AnthropicProvider(Provider):
    """Claude models through the Anthropic SDK, with exact token counts from the free count endpoint."""

    name = "anthropic"

    def __init__(
        self,
        *,
        model: str = "claude-opus-5-5",
        max_tokens: int = 4096,
        effort: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        api_key: str | None = None,
    ) -> None:
        """Creates the SDK client; with no `api_key`, the SDK reads credentials from the environment."""
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ProviderConfigError(
                "The anthropic package is required for this adapter: pip install 'provgauge[anthropic]'"
            ) from exc
        self._anthropic = anthropic
        client_kwargs: dict[str, Any] = {"timeout": timeout, "max_retries": max_retries}
        if api_key:
            client_kwargs["api_key"] = api_key
        # With no key given, the SDK resolves credentials from the environment.
        self.client = anthropic.Anthropic(**client_kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort

    def describe(self) -> str:
        """Provider, model, and effort setting, as the report prints them."""
        return f"{self.name}:{self.model}" + (f" (effort={self.effort})" if self.effort else "")

    def count_tokens(self, text: str) -> int | None:
        """Input tokens for `text` from the count endpoint, or None after a transient API error."""
        an = self._anthropic
        try:
            resp = self.client.messages.count_tokens(model=self.model, messages=[{"role": "user", "content": text}])
        except (an.AuthenticationError, an.PermissionDeniedError, an.NotFoundError, an.BadRequestError) as exc:
            raise ProviderConfigError(f"{self.describe()} token count: {type(exc).__name__}: {exc}") from exc
        except an.APIError:
            return None
        return int(resp.input_tokens)

    def generate(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int | None = None
    ) -> GenerationResult:
        """Calls the Messages API; a transient API error returns a result with `ok=False`."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "messages": messages,
        }
        if system is not None:
            kwargs["system"] = system
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}

        t0 = time.perf_counter()
        an = self._anthropic
        try:
            resp = self.client.messages.create(**kwargs)
        except (an.AuthenticationError, an.PermissionDeniedError, an.NotFoundError, an.BadRequestError) as exc:
            raise ProviderConfigError(f"{self.describe()}: {type(exc).__name__}: {exc}") from exc
        except an.APIError as exc:  # rate limits, server errors, and connection errors after SDK retries
            failed = GenerationResult(
                text="",
                model=self.model,
                provider=self.name,
                latency_ms=(time.perf_counter() - t0) * 1000,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )
            record_call(self, kwargs, failed)
            return failed

        latency_ms = (time.perf_counter() - t0) * 1000
        usage = resp.usage
        result = GenerationResult(
            text="".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip(),
            model=resp.model,
            provider=self.name,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            latency_ms=latency_ms,
            stop_reason=resp.stop_reason,
            request_id=getattr(resp, "_request_id", None),
        )
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            result.ok = False
            result.error = f"refusal (category={category})"
        record_call(self, kwargs, result, resp)
        return result
