"""Pricing table tests."""

from __future__ import annotations

from prompt_cache_lint.pricing import (
    DEFAULT_MODELS,
    PRICE_TABLE,
    Price,
    custom_price,
    price_table_rows,
    resolve_price,
)


def test_resolve_anthropic_exact():
    match = resolve_price("anthropic", "claude-sonnet-4")
    assert match.model_key == "claude-sonnet-4"
    assert match.exact


def test_resolve_anthropic_family():
    match = resolve_price("anthropic", "claude-sonnet-4-20250514")
    assert match.model_key == "claude-sonnet-4"
    assert not match.exact


def test_resolve_openai_mini_prefers_specific():
    match = resolve_price("openai", "gpt-4o-mini-2024")
    assert match.model_key == "gpt-4o-mini"


def test_resolve_openai_unknown_model_falls_back():
    match = resolve_price("openai", "some-future-model")
    assert match.model_key == DEFAULT_MODELS["openai"]


def test_resolve_unknown_provider_falls_back_to_openai():
    match = resolve_price("mystery", "unknown")
    assert match.model_key == DEFAULT_MODELS["openai"]


def test_resolve_no_model_uses_default():
    match = resolve_price("anthropic", None)
    assert match.model_key == DEFAULT_MODELS["anthropic"]


def test_price_from_dict_defaults():
    price = Price.from_dict({"input": 4.0})
    assert price.cached == 4.0
    assert price.write == 4.0
    assert price.output == 0.0


def test_price_from_dict_values():
    price = Price.from_dict({"input": 4.0, "cached": 0.4, "write": 5.0, "output": 12.0})
    assert price.to_dict() == {"input": 4.0, "cached": 0.4, "write": 5.0, "output": 12.0}


def test_custom_price_overrides_only_given_fields():
    base = Price(3.0, 0.3, 3.75, 15.0)
    price = custom_price(base, price_cached=0.2)
    assert price.input == 3.0
    assert price.cached == 0.2
    assert price.write == 3.75


def test_price_table_rows_contains_three_providers():
    providers = {row[0] for row in price_table_rows()}
    assert providers == {"openai", "anthropic", "gemini"}


def test_all_prices_are_positive():
    for provider, models in PRICE_TABLE.items():
        for model, price in models.items():
            assert price.input > 0, (provider, model)
            assert price.cached > 0, (provider, model)
            assert price.write > 0, (provider, model)


def test_gemini_resolution():
    match = resolve_price("gemini", "gemini-2.5-flash-001")
    assert match.model_key == "gemini-2.5-flash"
