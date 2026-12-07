"""Provider price table and resolution.

All prices are approximate public list prices in USD per 1,000,000 tokens and
are only used to compare "with caching" against "without caching". They are
not a billing source: override them with ``--price-input`` / ``--price-cached``
/ ``--price-write`` or ``--pricing prices.json`` when they drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

PRICE_NOTES = "approximate public list prices (USD per 1M tokens); override for your contract"


@dataclass(frozen=True)
class Price:
    input: float
    cached: float
    write: float
    output: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "input": self.input,
            "cached": self.cached,
            "write": self.write,
            "output": self.output,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> Price:
        return cls(
            input=float(data["input"]),
            cached=float(data.get("cached", data["input"])),
            write=float(data.get("write", data["input"])),
            output=float(data.get("output", 0.0)),
        )


PRICE_TABLE: Dict[str, Dict[str, Price]] = {
    "anthropic": {
        "claude-3-5-haiku": Price(0.80, 0.08, 1.00, 4.00),
        "claude-3-5-sonnet": Price(3.00, 0.30, 3.75, 15.00),
        "claude-3-opus": Price(15.00, 1.50, 18.75, 75.00),
        "claude-haiku-4": Price(1.00, 0.10, 1.25, 5.00),
        "claude-opus-4": Price(15.00, 1.50, 18.75, 75.00),
        "claude-sonnet-4": Price(3.00, 0.30, 3.75, 15.00),
    },
    "openai": {
        "gpt-4o-mini": Price(0.15, 0.075, 0.15, 0.60),
        "gpt-4o": Price(2.50, 1.25, 2.50, 10.00),
        "gpt-4.1-nano": Price(0.10, 0.025, 0.10, 0.40),
        "gpt-4.1-mini": Price(0.40, 0.10, 0.40, 1.60),
        "gpt-4.1": Price(2.00, 0.50, 2.00, 8.00),
        "o3-mini": Price(1.10, 0.55, 1.10, 4.40),
        "o3": Price(2.00, 0.50, 2.00, 8.00),
    },
    "gemini": {
        "gemini-2.0-flash": Price(0.10, 0.025, 0.10, 0.40),
        "gemini-2.5-flash": Price(0.30, 0.075, 0.30, 2.50),
        "gemini-2.5-pro": Price(1.25, 0.31, 1.25, 10.00),
    },
}

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4",
    "gemini": "gemini-2.5-pro",
}

PROVIDERS = tuple(PRICE_TABLE)


@dataclass
class PriceMatch:
    price: Price
    model_key: str
    exact: bool


def resolve_price(
    provider: str,
    model: Optional[str] = None,
    table: Optional[Dict[str, Dict[str, Price]]] = None,
) -> PriceMatch:
    """Pick the closest known price for ``model`` under ``provider``."""
    table = table or PRICE_TABLE
    provider = (provider or "").lower()
    models = table.get(provider)
    if not models:
        provider = "openai"
        models = table[provider]
    wanted = (model or "").lower()
    if wanted:
        for name in sorted(models, key=len, reverse=True):
            if name in wanted:
                return PriceMatch(models[name], name, name == wanted)
    default = DEFAULT_MODELS.get(provider) or sorted(models)[0]
    return PriceMatch(models[default], default, False)


def custom_price(
    base: Price,
    price_input: Optional[float] = None,
    price_cached: Optional[float] = None,
    price_write: Optional[float] = None,
) -> Price:
    return Price(
        input=price_input if price_input is not None else base.input,
        cached=price_cached if price_cached is not None else base.cached,
        write=price_write if price_write is not None else base.write,
        output=base.output,
    )


def price_table_rows() -> Tuple[Tuple[str, str, Price], ...]:
    rows = []
    for provider in PROVIDERS:
        for model in sorted(PRICE_TABLE[provider]):
            rows.append((provider, model, PRICE_TABLE[provider][model]))
    return tuple(rows)
