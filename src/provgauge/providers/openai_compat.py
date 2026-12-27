"""Adapter for any OpenAI-compatible chat-completions endpoint.

Covers the OpenAI API, Azure OpenAI, Gemini's OpenAI-compatible endpoint,
Together, Groq, and local servers such as vLLM, llama.cpp, and LM Studio. The
`openai` package loads only when a run selects this adapter.
"""

from __future__ import annotations

import time
from typing import Any

from .base import GenerationResult, Message, Provider, ProviderConfigError, content_text, record_call


class OpenAICompatProvider(Provider):
    """Any endpoint that serves the OpenAI chat completions API, through the OpenAI SDK."""

    name = "openai-compat"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        max_tokens: int = 1024,
        max_tokens_param: str = "max_tokens",
        temperature: float | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
    ) -> None:
        """Creates the SDK client for `base_url`; a keyless local server gets a placeholder key."""
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ProviderConfigError(
                "The openai package is required for this adapter: pip install 'provgauge[openai]'"
            ) from exc
        self._openai = openai
        # Keyless local servers still need a non-empty string for the SDK.
        self.client = openai.OpenAI(
            base_url=base_url, api_key=api_key or "not-needed", timeout=timeout, max_retries=max_retries
        )
        self.model = model
        self.base_url = base_url
        self.max_tokens = max_tokens
        # Some newer OpenAI models accept only `max_completion_tokens`.
        self.max_tokens_param = max_tokens_param
        # None sends no temperature, which some reasoning models require.
        self.temperature = temperature

    def describe(self) -> str:
        """Provider, model, and endpoint, as the report prints them."""
        return f"{self.name}:{self.model} @ {self.base_url}"

    def generate(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int | None = None
    ) -> GenerationResult:
        """Calls chat completions; a transient API error returns a result with `ok=False`."""
        chat: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
        chat += [{"role": m["role"], "content": content_text(m.get("content", ""))} for m in messages]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": chat,
            self.max_tokens_param: max_tokens or self.max_tokens,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        t0 = time.perf_counter()
        oa = self._openai
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except (oa.AuthenticationError, oa.PermissionDeniedError, oa.NotFoundError, oa.BadRequestError) as exc:
            raise ProviderConfigError(f"{self.describe()}: {type(exc).__name__}: {exc}") from exc
        except oa.APIError as exc:  # rate limits, server errors, and connection errors after SDK retries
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
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        result = GenerationResult(
            text=(choice.message.content or "").strip(),
            model=getattr(resp, "model", None) or self.model,
            provider=self.name,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=_billed_output_tokens(usage),
            latency_ms=latency_ms,
            stop_reason=getattr(choice, "finish_reason", None),
            request_id=getattr(resp, "id", None),
        )
        record_call(self, kwargs, result, resp)
        return result


def _billed_output_tokens(usage: Any) -> int:
    """Output tokens to bill, including reasoning tokens that some endpoints count outside `completion_tokens`.

    OpenAI includes reasoning tokens in `completion_tokens`, so its total equals prompt plus
    completion. Vertex AI's Gemini endpoint reports them only in `total_tokens` (and in
    `completion_tokens_details.reasoning_tokens`), so the difference is added back.
    """
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    total = getattr(usage, "total_tokens", 0) or 0
    return max(completion, total - prompt)
