"""Cache-hit and cost simulation for a sequence of request payloads."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .models import Turn
from .pricing import Price, PriceMatch, custom_price, resolve_price
from .tokens import common_prefix_chars, estimate_tokens

CACHE_MIN_TOKENS = 1024


def component_tokens(turn: Turn) -> List[int]:
    """Tokens of [system, tools, message 1, message 2, ...]."""
    return [estimate_tokens(turn.system_text)] + [estimate_tokens(turn.tools_text())] + [
        estimate_tokens(message.text) for message in turn.messages
    ]


def total_tokens(turn: Turn) -> int:
    return sum(component_tokens(turn))


def prefix_tokens(turn: Turn) -> int:
    """Tokens of everything before the final message (the cacheable prefix)."""
    components = component_tokens(turn)
    if len(turn.messages) == 0:
        return sum(components)
    return sum(components) - components[-1]


def prefix_text(turn: Turn) -> str:
    if turn.messages:
        parts = []
        if turn.system_text:
            parts.append(turn.system_text)
        if turn.tools:
            parts.append(turn.tools_text())
        parts.extend(message.text for message in turn.messages[:-1])
        return "\n".join(part for part in parts)
    return turn.full_text()


@dataclass
class TurnStats:
    turn: int
    total_tokens: int
    prefix_tokens: int
    cached_tokens: int
    written_tokens: int
    tail_tokens: int
    cache_enabled: bool
    hit_rate: float
    cost: float
    baseline: float
    savings: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn": self.turn,
            "total_tokens": self.total_tokens,
            "prefix_tokens": self.prefix_tokens,
            "cached_tokens": self.cached_tokens,
            "uncached_tokens": self.total_tokens - self.cached_tokens,
            "written_tokens": self.written_tokens,
            "cache_enabled": self.cache_enabled,
            "hit_rate": round(self.hit_rate, 6),
            "cost_usd": round(self.cost, 8),
            "baseline_usd": round(self.baseline, 8),
            "savings_usd": round(self.savings, 8),
        }


@dataclass
class Simulation:
    provider: str
    model: str
    price: Price
    price_model: str
    price_exact: bool
    turns: List[TurnStats] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(stat.total_tokens for stat in self.turns)

    @property
    def cached_tokens(self) -> int:
        return sum(stat.cached_tokens for stat in self.turns)

    @property
    def hit_rate(self) -> float:
        if not self.total_tokens:
            return 0.0
        return self.cached_tokens / self.total_tokens

    @property
    def cost(self) -> float:
        return sum(stat.cost for stat in self.turns)

    @property
    def baseline(self) -> float:
        return sum(stat.baseline for stat in self.turns)

    @property
    def savings(self) -> float:
        return self.baseline - self.cost

    @property
    def savings_ratio(self) -> float:
        if self.baseline <= 0:
            return 0.0
        return self.savings / self.baseline

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "price_model": self.price_model,
            "price_exact": self.price_exact,
            "price_per_million": self.price.to_dict(),
            "totals": {
                "turns": len(self.turns),
                "total_tokens": self.total_tokens,
                "cached_tokens": self.cached_tokens,
                "hit_rate": round(self.hit_rate, 6),
                "cost_usd": round(self.cost, 8),
                "baseline_usd": round(self.baseline, 8),
                "savings_usd": round(self.savings, 8),
                "savings_ratio": round(self.savings_ratio, 6),
            },
            "turns": [stat.to_dict() for stat in self.turns],
        }


def simulate(
    turns: List[Turn],
    provider: Optional[str] = None,
    model: Optional[str] = None,
    price: Optional[Price] = None,
    price_input: Optional[float] = None,
    price_cached: Optional[float] = None,
    price_write: Optional[float] = None,
    min_cache_tokens: int = CACHE_MIN_TOKENS,
) -> Simulation:
    """Estimate cache hits and cost for a trace.

    The model is deliberately simple and optimistic-but-honest: a turn can
    reuse at most the prefix shared with the previous turn, and cache-write
    premiums are charged on tokens new to the cache.
    """
    if not turns:
        raise ValueError("simulate() needs at least one turn")
    resolved_provider = (provider or turns[0].provider).lower()
    resolved_model = model or turns[0].model
    match: PriceMatch = resolve_price(resolved_provider, resolved_model)
    unit_price = price or match.price
    if price is None and any(
        value is not None for value in (price_input, price_cached, price_write)
    ):
        unit_price = custom_price(unit_price, price_input, price_cached, price_write)

    stats: List[TurnStats] = []
    previous_text: Optional[str] = None
    for turn in turns:
        components = component_tokens(turn)
        total = sum(components)
        prefix = prefix_tokens(turn)
        tail = total - prefix

        if previous_text is None:
            shared_chars = 0
        else:
            shared_chars = common_prefix_chars(previous_text, turn.full_text())
        shared_tokens = estimate_tokens(turn.full_text()[:shared_chars])

        cache_enabled = prefix >= min_cache_tokens
        if resolved_provider == "anthropic":
            cache_enabled = cache_enabled and turn.cache_breakpoints > 0
        cached = min(shared_tokens, prefix) if cache_enabled else 0
        written = max(0, prefix - cached) if cache_enabled else 0

        if cache_enabled:
            cost = (
                cached * unit_price.cached
                + written * unit_price.write
                + tail * unit_price.input
            ) / 1_000_000
        else:
            cost = total * unit_price.input / 1_000_000
        baseline = total * unit_price.input / 1_000_000
        hit_rate = (cached / total) if total else 0.0
        stats.append(
            TurnStats(
                turn=turn.index + 1,
                total_tokens=total,
                prefix_tokens=prefix,
                cached_tokens=cached,
                written_tokens=written,
                tail_tokens=tail,
                cache_enabled=cache_enabled,
                hit_rate=hit_rate,
                cost=cost,
                baseline=baseline,
                savings=baseline - cost,
            )
        )
        previous_text = turn.full_text()

    return Simulation(
        provider=resolved_provider,
        model=resolved_model,
        price=unit_price,
        price_model=match.model_key,
        price_exact=match.exact,
        turns=stats,
    )
