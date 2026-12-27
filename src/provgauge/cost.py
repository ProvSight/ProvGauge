"""Spend metering and the budget cap for runs that call paid models.

Every model call in a run passes through `MeteredProvider`, which adds the call's
cost to a `CostGuard`. The guard raises `BudgetExceeded` as soon as total spend
passes the cap. A run can supply prices for models missing from `PRICES` (the CLI's
`--price`, or a panel file's `prices`); supplied prices take precedence over `PRICES`.
Models with no price count as $0, and the guard records their names so the report can
state that spend on them was not metered.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .providers.base import GenerationResult, Message, Provider

# USD per 1M tokens: (input, output, cache read, cache write).
# Claude input/output/cache-read prices are Anthropic first-party rates as of
# 2026-11. Cache write assumes 1.25x input (5-minute TTL). Add other providers'
# models here, or pass a run's prices explicitly, to meter them.
Price = tuple[float, float, float, float]

PRICES: dict[str, Price] = {
    "claude-fable-5-2": (8.0, 40.0, 0.20, 10.0),
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
    "claude-opus-5": (5.0, 25.0, 0.50, 6.25),
    "claude-opus-4-8": (5.0, 25.0, 0.50, 6.25),
    "claude-opus-4-7": (5.0, 25.0, 0.50, 6.25),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.50),
    "claude-sonnet-5": (2.0, 10.0, 0.20, 2.50),
    "claude-sonnet-4-6": (3.0, 15.0, 0.30, 3.75),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-haiku-4-5": (1.0, 5.0, 0.10, 1.25),
}


def _longest_prefix(model: str, table: dict[str, Price]) -> Price | None:
    best: str | None = None
    for prefix in table:
        if model.startswith(prefix) and (best is None or len(prefix) > len(best)):
            best = prefix
    return table[best] if best else None


def price_for(model: str, overrides: dict[str, Price] | None = None) -> Price | None:
    """Longest-prefix match, so `claude-opus-5-5` never resolves to `claude-opus-5`.

    A match in `overrides` wins over `PRICES`, so a run can correct a built-in rate.
    """
    if overrides:
        hit = _longest_prefix(model, overrides)
        if hit is not None:
            return hit
    return _longest_prefix(model, PRICES)


def make_price(model: str, values: Sequence[float | str]) -> tuple[str, Price]:
    """Validates a supplied price: 2 numbers (input, output) or 4 (plus cache read, cache write).

    With 2 numbers, cache reads and writes are charged at the input rate. That can
    overstate spend for a provider with cache discounts, and never understates it.
    """
    model = (model or "").strip()
    if not model:
        raise ValueError("a price needs a model name")
    try:
        nums = [float(v) for v in values]
    except (TypeError, ValueError):
        raise ValueError(f"price for {model!r} must be numbers, got {values!r}") from None
    if len(nums) not in (2, 4) or any(n < 0 for n in nums):
        raise ValueError(f"price for {model!r} needs 2 or 4 non-negative numbers (USD per 1M tokens)")
    if len(nums) == 2:
        nums += [nums[0], nums[0]]
    return model, (nums[0], nums[1], nums[2], nums[3])


def parse_price(text: str) -> tuple[str, Price]:
    """Parses `MODEL=IN,OUT` or `MODEL=IN,OUT,CACHE_READ,CACHE_WRITE` (USD per 1M tokens)."""
    model, sep, rest = (text or "").partition("=")
    if not sep:
        raise ValueError(f"--price {text!r}: expected MODEL=INPUT,OUTPUT")
    return make_price(model, rest.split(","))


def cost_usd(result: GenerationResult, overrides: dict[str, Price] | None = None,
             requested_model: str | None = None) -> float:
    """Returns the USD cost of one call, or 0.0 when neither model name has a price.

    The model name the API returned is looked up first, then `requested_model`.
    """
    price = price_for(result.model, overrides)
    if price is None and requested_model:
        price = price_for(requested_model, overrides)
    if price is None:
        return 0.0
    pin, pout, pcr, pcw = price
    return (
        result.input_tokens * pin
        + result.output_tokens * pout
        + result.cache_read_tokens * pcr
        + result.cache_write_tokens * pcw
    ) / 1_000_000


class BudgetExceeded(Exception):
    """Total spend passed the run's budget cap."""


class CostGuard:
    """Accumulates spend and raises once it passes `limit_usd` (None disables the cap).

    `prices` holds the run's supplied prices, which take precedence over `PRICES`.
    """

    def __init__(self, limit_usd: float | None, prices: dict[str, Price] | None = None) -> None:
        """Starts a guard with no spend; `limit_usd` of None disables the cap."""
        self.limit = limit_usd
        self.prices: dict[str, Price] = dict(prices or {})
        self.spent = 0.0
        self.calls = 0
        self.unpriced_models: set[str] = set()

    def add(self, result: GenerationResult, requested_model: str | None = None) -> None:
        """Adds one call. The model name the API returned is looked up first, then the
        requested one, because providers can return a dated or prefixed name."""
        self.calls += 1
        priced = price_for(result.model, self.prices) or (
            requested_model and price_for(requested_model, self.prices))
        if not priced:
            self.unpriced_models.add(result.model)
        self.spent += cost_usd(result, self.prices, requested_model)
        if self.limit is not None and self.spent > self.limit:
            raise BudgetExceeded(f"spend ${self.spent:.4f} passed the ${self.limit:.2f} budget")


LEDGER_NAME = "spend_ledger.json"


def resume_spend(guard: CostGuard, out_dir: Path) -> int:
    """Loads earlier sessions' totals for this output directory into the guard.

    A resumed run reuses graded rows from the checkpoint, so its report must state the
    spend of every session that produced those rows, and the budget cap applies to that
    total. Returns the number of the session about to start.
    """
    path = Path(out_dir) / LEDGER_NAME
    if not path.exists():
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    guard.spent += float(data.get("spend_usd", 0.0))
    guard.calls += int(data.get("model_calls", 0))
    guard.unpriced_models.update(data.get("unpriced_models", []))
    return int(data.get("sessions", 0)) + 1


def save_spend(guard: CostGuard, out_dir: Path, session: int) -> None:
    """Writes the guard's running totals and the session number to the ledger in `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"spend_usd": guard.spent, "model_calls": guard.calls,
               "unpriced_models": sorted(guard.unpriced_models), "sessions": session}
    (out / LEDGER_NAME).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


class MeteredProvider(Provider):
    """Wraps a provider so that every call counts against a shared `CostGuard`."""

    def __init__(self, inner: Provider, guard: CostGuard) -> None:
        """Wraps `inner`; every `generate` call adds its cost to `guard`."""
        self.inner = inner
        self.guard = guard
        self.name = inner.name
        self.model = inner.model

    def generate(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int | None = None
    ) -> GenerationResult:
        """Calls the wrapped provider and adds the call's cost to the guard.

        Raises:
            BudgetExceeded: when this call takes total spend past the cap.
        """
        result = self.inner.generate(messages, system=system, max_tokens=max_tokens)
        self.guard.add(result, requested_model=self.model)
        return result

    def count_tokens(self, text: str) -> int | None:
        """Returns the wrapped provider's token count; token counts are free, so the guard skips them."""
        return self.inner.count_tokens(text)

    def describe(self) -> str:
        """Returns the wrapped provider's description."""
        return self.inner.describe()

    def __getattr__(self, attr: str) -> Any:
        """Forwards adapter attributes such as `base_url` to callers that inspect them."""
        if attr == "inner":  # not yet set (copy, pickle): avoid infinite recursion
            raise AttributeError(attr)
        return getattr(self.inner, attr)
