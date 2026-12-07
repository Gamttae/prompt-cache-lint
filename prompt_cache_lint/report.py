"""Render lint findings and simulations as table, Markdown or JSON."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence

from .analysis import Simulation
from .models import SUGGESTIONS, Finding, count_by_severity
from .tokens import estimate_tokens


def format_tokens(value: int) -> str:
    return f"{value:,}"


def format_usd(value: float) -> str:
    if value == 0:
        return "0.000000"
    if abs(value) < 0.0001:
        return f"{value:.8f}"
    return f"{value:.6f}"


def _percentage(value: float) -> str:
    return f"{value * 100:.1f}%"


def _escape_markdown(text: str) -> str:
    return text.replace("|", "\\|")


def render_table(headers: Sequence[str], rows: Sequence[Sequence[str]], aligns: str = "") -> str:
    """Render a plain-text table; ``aligns`` uses ``l``/``r`` per column."""
    columns = len(headers)
    aligns = (aligns + "l" * columns)[:columns]
    widths = [len(str(header)) for header in headers]
    for row in rows:
        for index in range(columns):
            widths[index] = max(widths[index], len(str(row[index])))

    def render_row(cells: Sequence[str]) -> str:
        parts = []
        for index, cell in enumerate(cells):
            text = str(cell)
            if aligns[index] == "r":
                parts.append(text.rjust(widths[index]))
            else:
                parts.append(text.ljust(widths[index]))
        return "  ".join(parts).rstrip()

    lines = [render_row(headers), render_row(["-" * width for width in widths])]
    lines.extend(render_row(row) for row in rows)
    return "\n".join(lines)


def _finding_rows(findings: Sequence[Finding]) -> List[List[str]]:
    rows = []
    for finding in findings:
        message = finding.message
        if finding.detail:
            message += " (" + finding.detail + ")"
        rows.append(
            [
                str(finding.turn),
                finding.code,
                (finding.severity or "info").upper(),
                message,
            ]
        )
    return rows


def _simulation_rows(simulation: Simulation) -> List[List[str]]:
    rows = []
    for stat in simulation.turns:
        rows.append(
            [
                str(stat.turn),
                format_tokens(stat.total_tokens),
                format_tokens(stat.prefix_tokens),
                format_tokens(stat.cached_tokens),
                _percentage(stat.hit_rate),
                format_usd(stat.cost),
                format_usd(stat.savings),
            ]
        )
    return rows


SIM_HEADERS = ["TURN", "TOKENS", "PREFIX", "CACHED", "HIT%", "COST($)", "SAVED($)"]
SIM_ALIGNS = "rrrrrrr"


def _input_line(path: str, turns: Sequence[Any]) -> str:
    apis = sorted({turn.api for turn in turns})
    models = sorted({turn.model for turn in turns})
    return (
        f"input  {path}  ({len(turns)} turn(s), {'/'.join(apis)}, "
        f"{'/'.join(models)})"
    )


def _totals_line(simulation: Simulation) -> str:
    line = (
        f"total  {len(simulation.turns)} turn(s) | "
        f"{format_tokens(simulation.total_tokens)} tokens | "
        f"{_percentage(simulation.hit_rate)} cached | "
        f"${format_usd(simulation.cost)} vs ${format_usd(simulation.baseline)} "
        f"(saved {_percentage(simulation.savings_ratio)})"
    )
    if not any(stat.cache_enabled for stat in simulation.turns):
        line += "  [caching never engages]"
    return line


def _price_line(simulation: Simulation) -> str:
    price = simulation.price
    exact = "" if simulation.price_exact else " (family match)"
    return (
        f"pricing  {simulation.provider}/{simulation.price_model}{exact}: "
        f"input ${price.input:g}/M, cached ${price.cached:g}/M, write ${price.write:g}/M"
    )


def _finding_summary(findings: Sequence[Finding]) -> str:
    counts = count_by_severity(list(findings))
    return (
        f"findings: {counts['error']} error(s), {counts['warning']} warning(s), "
        f"{counts['info']} info"
    )


def render_analyze(
    path: str,
    turns: Sequence[Any],
    findings: Sequence[Finding],
    simulation: Simulation,
    fmt: str = "table",
) -> str:
    if fmt == "json":
        return json.dumps(analyze_payload(path, turns, findings, simulation), indent=2)
    if fmt == "markdown":
        return _render_analyze_markdown(path, turns, findings, simulation)

    lines = [_input_line(path, turns), "", "Prompt-cache lint"]
    if findings:
        table = render_table(
            ["TURN", "CODE", "SEVERITY", "FINDING"], _finding_rows(findings)
        )
        lines.append("  " + table.replace("\n", "\n  "))
    else:
        lines.append("  no findings: the prefix looks cache-friendly")
    lines.append("  " + _finding_summary(findings))
    simulation_table = render_table(
        SIM_HEADERS, _simulation_rows(simulation), SIM_ALIGNS
    )
    lines.extend(
        [
            "",
            "Cache simulation (estimated tokens)",
            "  " + simulation_table.replace("\n", "\n  "),
            "  " + _totals_line(simulation),
            "  " + _price_line(simulation),
        ]
    )
    return "\n".join(lines)


def _render_analyze_markdown(
    path: str,
    turns: Sequence[Any],
    findings: Sequence[Finding],
    simulation: Simulation,
) -> str:
    lines = [f"## `{path}`", "", _input_line(path, turns), "", "### Prompt-cache lint", ""]
    if findings:
        lines.append("| Turn | Code | Severity | Finding |")
        lines.append("| ---: | --- | --- | --- |")
        for finding in findings:
            message = finding.message
            if finding.detail:
                message += " (" + finding.detail + ")"
            lines.append(
                f"| {finding.turn} | `{finding.code}` | "
                f"{(finding.severity or 'info').upper()} | {_escape_markdown(message)} |"
            )
    else:
        lines.append("No findings: the prefix looks cache-friendly.")
    lines.append("")
    lines.append("### Cache simulation")
    lines.append("")
    lines.append("| Turn | Tokens | Prefix | Cached | Hit rate | Cost (USD) | Saved (USD) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for stat in simulation.turns:
        lines.append(
            f"| {stat.turn} | {format_tokens(stat.total_tokens)} | "
            f"{format_tokens(stat.prefix_tokens)} | {format_tokens(stat.cached_tokens)} | "
            f"{_percentage(stat.hit_rate)} | {format_usd(stat.cost)} | "
            f"{format_usd(stat.savings)} |"
        )
    lines.append("")
    lines.append(_totals_line(simulation))
    lines.append("")
    lines.append(_price_line(simulation))
    return "\n".join(lines)


def analyze_payload(
    path: str,
    turns: Sequence[Any],
    findings: Sequence[Finding],
    simulation: Simulation,
) -> Dict[str, Any]:
    counts = count_by_severity(list(findings))
    return {
        "tool": "prompt-cache-lint",
        "input": {
            "path": path,
            "turns": len(turns),
            "apis": sorted({turn.api for turn in turns}),
            "models": sorted({turn.model for turn in turns}),
            "turn_details": [turn.to_dict() for turn in turns],
        },
        "findings": [finding.to_dict() for finding in findings],
        "summary": counts,
        "simulation": simulation.to_dict(),
    }


def render_simulate(
    path: str,
    turns: Sequence[Any],
    simulation: Simulation,
    finding_count: int = 0,
    fmt: str = "table",
) -> str:
    if fmt == "json":
        return json.dumps(simulate_payload(path, turns, simulation, finding_count), indent=2)
    if fmt == "markdown":
        lines = [
            f"## `{path}`",
            "",
            _input_line(path, turns),
            "",
            "| Turn | Tokens | Prefix | Cached | Hit rate | Cost (USD) | Saved (USD) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for stat in simulation.turns:
            lines.append(
                f"| {stat.turn} | {format_tokens(stat.total_tokens)} | "
                f"{format_tokens(stat.prefix_tokens)} | {format_tokens(stat.cached_tokens)} | "
                f"{_percentage(stat.hit_rate)} | {format_usd(stat.cost)} | "
                f"{format_usd(stat.savings)} |"
            )
        lines.extend(["", _totals_line(simulation), "", _price_line(simulation)])
        return "\n".join(lines)

    lines = [
        _input_line(path, turns),
        "",
        render_table(SIM_HEADERS, _simulation_rows(simulation), SIM_ALIGNS),
        "",
        _totals_line(simulation),
        _price_line(simulation),
    ]
    if finding_count:
        lines.append(f"lint: {finding_count} finding(s); run `analyze` for details")
    return "\n".join(lines)


def simulate_payload(
    path: str,
    turns: Sequence[Any],
    simulation: Simulation,
    finding_count: int = 0,
) -> Dict[str, Any]:
    return {
        "tool": "prompt-cache-lint",
        "input": {
            "path": path,
            "turns": len(turns),
            "apis": sorted({turn.api for turn in turns}),
            "models": sorted({turn.model for turn in turns}),
        },
        "lint_findings": finding_count,
        "simulation": simulation.to_dict(),
    }


def render_fix(
    path: str,
    actions: Sequence[str],
    recommendations: Sequence[Dict[str, Any]],
    output_path: str = "",
    count: int = 0,
    fmt: str = "table",
) -> str:
    if fmt == "json":
        return json.dumps(
            {
                "tool": "prompt-cache-lint",
                "input": {"path": path, "turns": count},
                "actions": list(actions),
                "recommendations": list(recommendations),
                "output": output_path or None,
            },
            indent=2,
        )
    if fmt == "markdown":
        lines = [f"## Fix plan for `{path}`", ""]
        if actions:
            lines.extend(f"- {action}" for action in actions)
        else:
            lines.append("Nothing to normalize: tool definitions are already canonical.")
        if recommendations:
            lines.extend(
                [
                    "",
                    "| Turn | Code | Recommendation |",
                    "| ---: | --- | --- |",
                ]
            )
            for item in recommendations:
                lines.append(
                    f"| {item['turn']} | `{item['code']}` | "
                    f"{_escape_markdown(item['suggestion'])} |"
                )
        if output_path:
            lines.extend(["", f"Wrote {output_path} ({count} request(s))."])
        return "\n".join(lines)

    lines = [f"fix plan for {path}  ({count} turn(s))"]
    if actions:
        lines.extend(f"  - {action}" for action in actions)
    else:
        lines.append("  nothing to normalize: tool definitions are already canonical")
    if recommendations:
        lines.append("")
        lines.append("recommendations")
        for item in recommendations:
            lines.append(
                f"  turn {item['turn']}  {item['code']}  {item['suggestion']}"
            )
    if output_path:
        lines.append("")
        lines.append(f"wrote {output_path} ({count} request(s))")
    return "\n".join(lines)


def recommendation_rows(findings: Sequence[Finding]) -> List[Dict[str, Any]]:
    seen = set()
    rows: List[Dict[str, Any]] = []
    for finding in findings:
        key = (finding.turn, finding.code)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "turn": finding.turn,
                "code": finding.code,
                "severity": finding.severity,
                "suggestion": SUGGESTIONS.get(finding.code, finding.message),
            }
        )
    return rows


def estimate_only(text: str) -> int:
    """Small helper kept public for tests and ad-hoc use."""
    return estimate_tokens(text)
