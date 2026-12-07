"""Token estimation and cache/cost simulation tests."""

from __future__ import annotations

import math

import pytest
from helpers import LONG_TEXT, anthropic_payload, make_turns, openai_payload

from prompt_cache_lint.analysis import (
    component_tokens,
    prefix_text,
    prefix_tokens,
    simulate,
    total_tokens,
)
from prompt_cache_lint.pricing import Price
from prompt_cache_lint.tokens import (
    common_prefix_chars,
    common_prefix_tokens,
    estimate_tokens,
    is_cjk,
)


def test_estimate_empty():
    assert estimate_tokens("") == 0


def test_estimate_ascii():
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 401) == 101


def test_estimate_cjk():
    assert estimate_tokens("\uac00\ub098\ub2e4") == 3


def test_is_cjk_ranges():
    assert is_cjk("\uac00")
    assert is_cjk("\u4e00")
    assert not is_cjk("a")


def test_common_prefix_chars():
    assert common_prefix_chars("abcdef", "abcxyz") == 3


def test_common_prefix_chars_empty():
    assert common_prefix_chars("", "abc") == 0
    assert common_prefix_chars("abc", "") == 0


def test_common_prefix_tokens():
    assert common_prefix_tokens("a" * 400, "a" * 400 + "b") == 100


def test_component_tokens_shape():
    payload = openai_payload(
        system="abcd", messages=[{"role": "user", "content": "efgh"}]
    )
    turn = make_turns([payload])[0]
    components = component_tokens(turn)
    assert len(components) == 3
    assert components[0] == 1


def test_total_and_prefix_tokens():
    turn = make_turns(
        [openai_payload(system="a" * 40, messages=[{"role": "user", "content": "b" * 40}])]
    )[0]
    assert total_tokens(turn) == 20
    assert prefix_tokens(turn) == 10


def test_prefix_text_excludes_last_message():
    turn = make_turns(
        [openai_payload(system="sys", messages=[{"role": "user", "content": "tail"}])]
    )[0]
    assert "sys" in prefix_text(turn)
    assert "tail" not in prefix_text(turn)


def test_anthropic_without_breakpoints_never_caches():
    turns = make_turns([anthropic_payload(system=LONG_TEXT)] * 2)
    simulation = simulate(turns)
    assert all(not stat.cache_enabled for stat in simulation.turns)
    assert simulation.cached_tokens == 0
    assert simulation.cost == pytest.approx(simulation.baseline)


def test_anthropic_with_breakpoints_caches_later_turns():
    payloads = [
        anthropic_payload(
            system=LONG_TEXT,
            cache_control=True,
            messages=[{"role": "user", "content": "one"}],
        ),
        anthropic_payload(
            system=LONG_TEXT,
            cache_control=True,
            messages=[
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "reply"},
            ],
        ),
    ]
    simulation = simulate(make_turns(payloads))
    assert simulation.turns[1].cache_enabled
    assert simulation.turns[1].cached_tokens > 0
    assert simulation.turns[1].hit_rate > 0.5


def test_openai_cache_enabled_for_long_prefix():
    turns = make_turns([openai_payload(system=LONG_TEXT)] * 2)
    simulation = simulate(turns)
    assert simulation.turns[0].cache_enabled
    # a single identical turn cannot reuse anything, but writes are free for OpenAI
    assert simulation.turns[0].cached_tokens == 0


def test_openai_short_prefix_disabled():
    turns = make_turns([openai_payload(system="short")] * 2)
    simulation = simulate(turns)
    assert not simulation.turns[0].cache_enabled


def test_single_turn_hit_rate_zero():
    simulation = simulate(make_turns([openai_payload(system=LONG_TEXT)]))
    assert simulation.hit_rate == 0.0
    assert simulation.savings == pytest.approx(0.0)


def test_two_turn_cache_savings_positive():
    payloads = [
        openai_payload(system=LONG_TEXT, messages=[{"role": "user", "content": "first"}]),
        openai_payload(
            system=LONG_TEXT,
            messages=[
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "ok"},
            ],
        ),
    ]
    simulation = simulate(make_turns(payloads))
    assert simulation.savings > 0
    assert simulation.savings_ratio > 0


def test_custom_price_applied():
    turns = make_turns([openai_payload(system="short")])
    simulation = simulate(turns, price=Price(input=100.0, cached=10.0, write=100.0))
    assert simulation.price.input == 100.0
    assert simulation.turns[0].baseline == pytest.approx(total_tokens(turns[0]) / 1_000_000 * 100)


def test_price_override_keywords():
    turns = make_turns([openai_payload(system="short")])
    simulation = simulate(turns, price_input=10.0, price_cached=1.0, price_write=12.0)
    assert simulation.price.input == 10.0
    assert simulation.price.write == 12.0


def test_simulation_serializes():
    simulation = simulate(make_turns([openai_payload()]))
    data = simulation.to_dict()
    assert data["totals"]["turns"] == 1
    assert "cost_usd" in data["turns"][0]


def test_min_cache_tokens_option():
    turns = make_turns([openai_payload(system=LONG_TEXT)] * 2)
    simulation = simulate(turns, min_cache_tokens=100_000)
    assert not simulation.turns[0].cache_enabled


def test_turn_stats_rounding():
    simulation = simulate(make_turns([openai_payload()]))
    stat = simulation.turns[0].to_dict()
    assert isinstance(stat["hit_rate"], float)
    assert stat["uncached_tokens"] == stat["total_tokens"] - stat["cached_tokens"]


def test_token_estimate_never_negative():
    assert estimate_tokens(" ") >= 1
    assert estimate_tokens("\n") >= 1
    assert math.ceil(400 / 4) == 100
