"""Tests for model prices, the cost guard, and the metered provider."""

import pytest

from provgauge.cost import BudgetExceeded, CostGuard, MeteredProvider, cost_usd, price_for
from provgauge.providers.base import GenerationResult
from provgauge.providers.mock import MockProvider


def test_longest_prefix_price_lookup() -> None:
    """price_for returns the price of the longest matching model prefix, or None."""
    assert price_for("claude-opus-5-5") == (4.0, 20.0, 0.20, 5.0)
    assert price_for("claude-opus-5") == (5.0, 25.0, 0.50, 6.25)
    assert price_for("gpt-unknown") is None


def test_cost_usd() -> None:
    """cost_usd converts input and output tokens to dollars at the model's rates."""
    r = GenerationResult(text="", model="claude-opus-5-5", provider="anthropic",
                         input_tokens=1_000_000, output_tokens=100_000)
    assert cost_usd(r) == pytest.approx(4.0 + 2.0)


def test_guard_trips_and_tracks_unpriced_models() -> None:
    """CostGuard records unpriced models at zero cost and raises BudgetExceeded past the limit."""
    guard = CostGuard(limit_usd=1.0)
    guard.add(GenerationResult(text="", model="local-llama", provider="openai-compat", input_tokens=10**9))
    assert guard.spent == 0.0 and guard.unpriced_models == {"local-llama"}
    with pytest.raises(BudgetExceeded):
        guard.add(GenerationResult(text="", model="claude-opus-5-5", provider="anthropic", input_tokens=500_000))


def test_metered_provider_counts_calls_and_exposes_inner_attributes() -> None:
    """MeteredProvider counts calls and delegates attribute access to the inner provider."""
    guard = CostGuard(None)
    inner = MockProvider(model="mock-x")
    metered = MeteredProvider(inner, guard)
    metered.generate([{"role": "user", "content": "hi"}])
    assert guard.calls == 1
    assert metered.knowledge == {}  # delegated attribute
    assert metered.describe() == "mock:mock-x"


def test_parse_price_fills_cache_rates_from_input() -> None:
    """parse_price fills missing cache rates with the input rate and rejects malformed specifications."""
    from provgauge.cost import parse_price

    assert parse_price("gpt-5-mini=0.25,2") == ("gpt-5-mini", (0.25, 2.0, 0.25, 0.25))
    assert parse_price("m=1,2,0.1,1.5") == ("m", (1.0, 2.0, 0.1, 1.5))
    for bad in ("gpt-5-mini", "=1,2", "m=1", "m=1,2,3", "m=a,b", "m=-1,2"):
        with pytest.raises(ValueError):
            parse_price(bad)


def test_supplied_prices_override_builtin_and_match_requested_model() -> None:
    """Supplied prices override built-in prices and match the requested model name when the returned name differs."""
    guard = CostGuard(None, {"claude-opus-5-5": (1.0, 1.0, 1.0, 1.0), "gemini-3.8-flash": (2.0, 4.0, 2.0, 2.0)})
    guard.add(GenerationResult(text="", model="claude-opus-5-5", provider="anthropic", input_tokens=1_000_000))
    assert guard.spent == pytest.approx(1.0)  # supplied rate, not the built-in $4
    # Vertex returns "google/gemini-3.8-flash"; the requested name still finds the price.
    guard.add(GenerationResult(text="", model="google/gemini-3.8-flash", provider="openai-compat",
                               output_tokens=1_000_000), requested_model="gemini-3.8-flash")
    assert guard.spent == pytest.approx(5.0)
    assert guard.unpriced_models == set()
