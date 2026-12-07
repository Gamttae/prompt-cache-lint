"""Report rendering tests."""

from __future__ import annotations

import json

from helpers import LONG_TEXT, make_turns, openai_payload

from prompt_cache_lint.analysis import simulate
from prompt_cache_lint.report import (
    analyze_payload,
    format_tokens,
    format_usd,
    recommendation_rows,
    render_analyze,
    render_fix,
    render_simulate,
    render_table,
    simulate_payload,
)
from prompt_cache_lint.rules import lint_turns


def _report_data():
    payloads = [
        openai_payload(system="Current date: 2026-12-07"),
        openai_payload(system="Current date: 2026-12-08"),
    ]
    turns = make_turns(payloads)
    findings = lint_turns(turns)
    simulation = simulate(turns)
    return turns, findings, simulation


def test_format_tokens():
    assert format_tokens(1234) == "1,234"


def test_format_usd_zero():
    assert format_usd(0) == "0.000000"


def test_format_usd_small():
    assert format_usd(0.00001) == "0.00001000"


def test_format_usd_normal():
    assert format_usd(0.0123456) == "0.012346"


def test_render_table_aligns_right():
    text = render_table(["A", "BB"], [["1", "2"]], "lr")
    lines = text.splitlines()
    assert lines[0].startswith("A")
    assert lines[2].endswith("2")


def test_render_table_has_separator():
    text = render_table(["X"], [["y"]])
    assert text.splitlines()[1].strip().startswith("-")


def test_render_analyze_table():
    turns, findings, simulation = _report_data()
    text = render_analyze("trace.jsonl", turns, findings, simulation)
    assert "Prompt-cache lint" in text
    assert "PCL001" in text
    assert "Cache simulation" in text
    assert "total" in text


def test_render_analyze_no_findings():
    turns = make_turns([openai_payload(system=LONG_TEXT)])
    text = render_analyze("clean.json", turns, [], simulate(turns))
    assert "no findings" in text


def test_render_analyze_markdown():
    turns, findings, simulation = _report_data()
    text = render_analyze("trace.jsonl", turns, findings, simulation, "markdown")
    assert "| Turn | Code | Severity | Finding |" in text
    assert "PCL001" in text


def test_render_analyze_json():
    turns, findings, simulation = _report_data()
    data = json.loads(render_analyze("trace.jsonl", turns, findings, simulation, "json"))
    assert data["tool"] == "prompt-cache-lint"
    assert data["input"]["turns"] == 2
    assert data["findings"]
    assert "simulation" in data


def test_analyze_payload_summary_counts():
    turns, findings, simulation = _report_data()
    data = analyze_payload("t", turns, findings, simulation)
    assert data["summary"]["error"] >= 1


def test_render_simulate_table():
    turns = make_turns([openai_payload(system=LONG_TEXT)] * 2)
    text = render_simulate("trace.json", turns, simulate(turns))
    assert "TURN" in text
    assert "HIT%" in text
    assert "pricing" in text


def test_render_simulate_markdown():
    turns = make_turns([openai_payload()])
    text = render_simulate("t", turns, simulate(turns), fmt="markdown")
    assert "| Turn | Tokens |" in text


def test_render_simulate_json():
    turns = make_turns([openai_payload()])
    data = json.loads(render_simulate("t", turns, simulate(turns), 2, "json"))
    assert data["lint_findings"] == 2
    assert data["simulation"]["totals"]["turns"] == 1


def test_simulate_payload_shape():
    turns = make_turns([openai_payload()])
    data = simulate_payload("t", turns, simulate(turns))
    assert data["input"]["turns"] == 1


def test_render_fix_actions():
    text = render_fix("t", ["sorted 2 tool definition(s) by name"], [])
    assert "sorted 2 tool" in text


def test_render_fix_empty():
    text = render_fix("t", [], [])
    assert "nothing to normalize" in text.lower()


def test_render_fix_markdown_escapes_pipe():
    rows = [{"turn": 1, "code": "PCL001", "suggestion": "a | b"}]
    text = render_fix("t", ["x"], rows, fmt="markdown")
    assert "a \\| b" in text


def test_render_fix_json():
    rows = [{"turn": 1, "code": "PCL001", "suggestion": "fix it"}]
    data = json.loads(render_fix("t", ["a"], rows, "out.json", 3, "json"))
    assert data["output"] == "out.json"
    assert data["actions"] == ["a"]


def test_recommendation_rows_dedupe():
    turns = make_turns([openai_payload(system="Current date: 2026-12-07")])
    findings = lint_turns(turns)
    rows = recommendation_rows(findings)
    keys = [(row["turn"], row["code"]) for row in rows]
    assert len(keys) == len(set(keys))


def test_render_analyze_disabled_cache_note():
    turns = make_turns([openai_payload(system="short")])
    text = render_analyze("t", turns, [], simulate(turns))
    assert "caching never engages" in text
