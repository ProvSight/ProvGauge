"""Model interface shared by every adapter."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

# A message is a plain dict: {"role": "user" | "assistant", "content": str}.
Message = dict[str, Any]


class ProviderConfigError(RuntimeError):
    """A configuration problem (bad key, unknown model, malformed request).

    Retrying cannot fix these, so a run stops instead of recording one error
    per question.
    """


@dataclass
class GenerationResult:
    """One model call: the text plus the usage and latency the cost layer needs."""

    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_ms: float = 0.0
    stop_reason: str | None = None
    request_id: str | None = None
    ok: bool = True
    error: str | None = None


class Provider:
    """Every diagnostic calls models through this interface."""

    name: str = "base"
    model: str = ""

    def generate(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int | None = None
    ) -> GenerationResult:
        """Sends `messages` with an optional system prompt and returns the reply with its usage.

        Adapters report a transient failure as a result with `ok=False` and raise
        `ProviderConfigError` for a configuration problem.
        """
        raise NotImplementedError

    def count_tokens(self, text: str) -> int | None:
        """Input tokens for `text` as one user message, or None when the provider cannot count."""
        return None

    def describe(self) -> str:
        """Provider and model, as the report prints them."""
        return f"{self.name}:{self.model}"


def content_text(content: Any) -> str:
    """Flatten list-of-blocks message content to plain text."""
    if isinstance(content, list):
        return "".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type", "text") == "text"
        )
    return str(content)


CALL_LOG_ENV = "PROVGAUGE_CALL_LOG"
_call_log_lock = threading.Lock()


def _jsonable(obj: Any) -> Any:
    """Returns `obj` as JSON-serializable data, using the SDK's `model_dump` when present."""
    if obj is None:
        return None
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json")
        except (TypeError, ValueError):  # pragma: no cover - depends on the SDK version
            return json.loads(json.dumps(dump(), default=str))
    return json.loads(json.dumps(obj, default=str))


def record_call(provider: Provider, request: dict[str, Any], result: GenerationResult, raw: Any = None) -> None:
    """Appends one model call to the JSONL file that `PROVGAUGE_CALL_LOG` names; does nothing when it is unset.

    Each line holds the full request parameters (model, messages, system prompt, token
    limit, sampling and effort settings), the parsed result with usage, the model
    identifier that the API returned, and the raw response body. The log never
    contains an API key, because the adapters pass keys to the SDK client and not
    in the request. The file can contain dataset text, so it belongs with local run
    outputs.
    """
    path = os.environ.get(CALL_LOG_ENV)
    if not path:
        return
    line = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "provider": provider.name,
        "describe": provider.describe(),
        "base_url": getattr(provider, "base_url", None),
        "request": _jsonable(request),
        "result": asdict(result),
        "raw_response": _jsonable(raw),
    }
    text = json.dumps(line, ensure_ascii=False, default=str)
    with _call_log_lock, open(path, "a", encoding="utf-8") as fh:
        fh.write(text + "\n")
