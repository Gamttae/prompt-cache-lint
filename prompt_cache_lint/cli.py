"""Command-line interface for prompt-cache-lint."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional, Sequence

from . import __version__
from .analysis import simulate
from .fix import normalize_trace, suggestions, write_payloads
from .loaders import InputError, load_turns
from .models import SUGGESTIONS, Finding
from .pricing import Price, custom_price, resolve_price
from .report import render_analyze, render_fix, render_simulate
from .rules import LintOptions, has_errors, lint_turns

EPILOG = """examples:
  prompt-cache-lint analyze trace.jsonl
  prompt-cache-lint analyze trace.jsonl --fail-on-error --min-hit-rate 0.6
  prompt-cache-lint simulate trace.jsonl --format markdown --model claude-sonnet-4
  prompt-cache-lint analyze requests.jsonl.gz --format json > report.json
  prompt-cache-lint fix trace.jsonl --fix-out canonical.jsonl

exit codes:
  0  report produced and every gate passed
  2  a gate failed (--fail-on-error or --min-hit-rate), or bad arguments
  3  the input could not be read or parsed
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt-cache-lint",
        description=(
            "Lint LLM request traces for prompt-cache killers (timestamps in the prefix, "
            "tool reordering, drifting system prompts) and estimate cache hit rate and cost."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="{analyze,simulate,fix}")

    analyze = subparsers.add_parser(
        "analyze", help="run every lint rule and show the cache simulation"
    )
    _add_common(analyze, gates=True)

    simulate_parser = subparsers.add_parser(
        "simulate", help="show per-turn cache hit rate and estimated cost"
    )
    _add_common(simulate_parser, gates=True)

    fix = subparsers.add_parser(
        "fix", help="normalize tool definitions to canonical JSON and print recommendations"
    )
    _add_common(fix, gates=True)
    fix.add_argument(
        "--fix-out",
        metavar="FILE",
        help="write normalized request payloads to FILE (.jsonl writes one request per line)",
    )
    return parser


def _add_common(parser: argparse.ArgumentParser, gates: bool = False) -> None:
    parser.add_argument(
        "path",
        help="request payloads: .json, .jsonl, .jsonl.gz, or - to read JSON(L) from stdin",
    )
    parser.add_argument(
        "--format",
        choices=("table", "markdown", "json"),
        default="table",
        help="output format (default: table)",
    )
    parser.add_argument(
        "--provider",
        choices=("auto", "openai", "anthropic", "gemini"),
        default="auto",
        help="override the detected provider for pricing and provider rules",
    )
    parser.add_argument("--model", help="override the model name used for pricing")
    parser.add_argument(
        "--min-cache-tokens",
        type=int,
        default=1024,
        metavar="N",
        help="provider cache minimum in tokens (default: 1024)",
    )
    parser.add_argument(
        "--pricing",
        metavar="FILE",
        help='custom price JSON: {"input": 3, "cached": 0.3, "write": 3.75} (USD per 1M)',
    )
    parser.add_argument("--price-input", type=float, metavar="USD", help="input price per 1M")
    parser.add_argument("--price-cached", type=float, metavar="USD", help="cached price per 1M")
    parser.add_argument("--price-write", type=float, metavar="USD", help="cache-write price per 1M")
    if gates:
        parser.add_argument(
            "--min-hit-rate",
            type=float,
            metavar="RATIO",
            help="exit 2 when the aggregate cache hit rate is below RATIO (0-1)",
        )
        parser.add_argument(
            "--fail-on-error",
            action="store_true",
            help="exit 2 when any error-severity finding is produced",
        )


def _load_custom_price(args: argparse.Namespace) -> Optional[Price]:
    if not args.pricing:
        return None
    try:
        with open(args.pricing, encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise InputError(f"cannot read pricing file {args.pricing}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise InputError(f"{args.pricing}: invalid JSON ({exc.msg})") from exc
    if not isinstance(data, dict) or "input" not in data:
        raise InputError(f"{args.pricing}: expected an object with an 'input' price")
    try:
        return Price.from_dict(data)
    except (KeyError, TypeError, ValueError) as exc:
        raise InputError(f"{args.pricing}: invalid price value ({exc})") from exc


def _effective_price(args: argparse.Namespace, turns: Sequence) -> Price:
    provider = args.provider if args.provider != "auto" else turns[0].provider
    model = args.model or turns[0].model
    custom = _load_custom_price(args)
    base = custom or resolve_price(provider, model).price
    if any(value is not None for value in (args.price_input, args.price_cached, args.price_write)):
        base = custom_price(base, args.price_input, args.price_cached, args.price_write)
    return base


def _gate(
    args: argparse.Namespace,
    findings: Sequence[Finding],
    simulation,
) -> int:
    problems: List[str] = []
    if getattr(args, "fail_on_error", False) and has_errors(findings):
        problems.append("error-severity findings present (--fail-on-error)")
    minimum = getattr(args, "min_hit_rate", None)
    if minimum is not None and simulation.hit_rate + 1e-12 < minimum:
        problems.append(
            f"cache hit rate {simulation.hit_rate * 100:.1f}% < "
            f"{minimum * 100:.1f}% (--min-hit-rate)"
        )
    if problems:
        for problem in problems:
            print(f"gate failed: {problem}", file=sys.stderr)
        return 2
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0

    try:
        turns = load_turns(args.path, model=args.model)
    except InputError as exc:
        print(f"prompt-cache-lint: {exc}", file=sys.stderr)
        return 3

    provider = None if args.provider == "auto" else args.provider
    options = LintOptions(min_cache_tokens=args.min_cache_tokens)
    findings = lint_turns(turns, options)

    try:
        unit_price = _effective_price(args, turns)
    except InputError as exc:
        print(f"prompt-cache-lint: {exc}", file=sys.stderr)
        return 3

    simulation = simulate(
        turns,
        provider=provider,
        model=args.model,
        price=unit_price,
        min_cache_tokens=args.min_cache_tokens,
    )

    if args.command == "analyze":
        print(render_analyze(args.path, turns, findings, simulation, args.format))
        return _gate(args, findings, simulation)

    if args.command == "simulate":
        print(render_simulate(args.path, turns, simulation, len(findings), args.format))
        return _gate(args, findings, simulation)

    actions, payloads = normalize_trace(turns)
    recommendations = suggestions(findings, SUGGESTIONS)
    output_path = args.fix_out or ""
    if output_path:
        try:
            write_payloads(output_path, payloads, args.path)
        except OSError as exc:
            print(f"prompt-cache-lint: cannot write {output_path}: {exc}", file=sys.stderr)
            return 3
    print(
        render_fix(
            args.path,
            actions,
            recommendations,
            output_path=output_path,
            count=len(payloads),
            fmt=args.format,
        )
    )
    return _gate(args, findings, simulation)


if __name__ == "__main__":
    sys.exit(main())
