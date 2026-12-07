"""CLI integration tests."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import pytest
from helpers import LONG_TEXT, openai_payload, tool

from prompt_cache_lint.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def write_jsonl(tmp_path, payloads, name="trace.jsonl"):
    path = tmp_path / name
    path.write_text(
        "\n".join(json.dumps(payload) for payload in payloads) + "\n", encoding="utf-8"
    )
    return path


def test_analyze_table_ok(tmp_path, capsys):
    path = write_jsonl(tmp_path, [openai_payload(system="Current date: 2026-12-07")])
    code = main(["analyze", str(path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Prompt-cache lint" in out
    assert "PCL001" in out


def test_analyze_json(tmp_path, capsys):
    path = write_jsonl(tmp_path, [openai_payload(system=LONG_TEXT)])
    assert main(["analyze", str(path), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["input"]["turns"] == 1
    assert data["findings"] == []


def test_analyze_markdown(tmp_path, capsys):
    path = write_jsonl(tmp_path, [openai_payload(system="Current date: 2026-12-07")])
    assert main(["analyze", str(path), "--format", "markdown"]) == 0
    assert "| Turn | Code |" in capsys.readouterr().out


def test_simulate_table(tmp_path, capsys):
    path = write_jsonl(tmp_path, [openai_payload(system=LONG_TEXT)] * 2)
    assert main(["simulate", str(path)]) == 0
    out = capsys.readouterr().out
    assert "HIT%" in out
    assert "pricing" in out


def test_simulate_json(tmp_path, capsys):
    path = write_jsonl(tmp_path, [openai_payload()])
    assert main(["simulate", str(path), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["simulation"]["totals"]["turns"] == 1


def test_fix_prints_plan(tmp_path, capsys):
    path = write_jsonl(tmp_path, [openai_payload(tools=[tool("zeta"), tool("alpha")])])
    assert main(["fix", str(path)]) == 0
    out = capsys.readouterr().out
    assert "fix plan" in out
    assert "sorted 2 tool" in out


def test_fix_out_sorts_tools(tmp_path, capsys):
    path = write_jsonl(tmp_path, [openai_payload(tools=[tool("zeta"), tool("alpha")])])
    out_path = tmp_path / "fixed.jsonl"
    assert main(["fix", str(path), "--fix-out", str(out_path)]) == 0
    fixed = json.loads(out_path.read_text(encoding="utf-8").splitlines()[0])
    names = [item["function"]["name"] for item in fixed["tools"]]
    assert names == ["alpha", "zeta"]
    assert "wrote" in capsys.readouterr().out


def test_fix_json_output(tmp_path, capsys):
    path = write_jsonl(tmp_path, [openai_payload(tools=[tool("zeta"), tool("alpha")])])
    assert main(["fix", str(path), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["actions"]


def test_fail_on_error_triggers(tmp_path, capsys):
    path = write_jsonl(tmp_path, [openai_payload(system="Current date: 2026-12-07")])
    code = main(["analyze", str(path), "--fail-on-error"])
    captured = capsys.readouterr()
    assert code == 2
    assert "gate failed" in captured.err


def test_fail_on_error_passes_clean_trace(tmp_path, capsys):
    path = write_jsonl(tmp_path, [openai_payload(system=LONG_TEXT)] * 3)
    assert main(["analyze", str(path), "--fail-on-error"]) == 0


def test_min_hit_rate_triggers_single_turn(tmp_path, capsys):
    path = write_jsonl(tmp_path, [openai_payload(system=LONG_TEXT)])
    code = main(["simulate", str(path), "--min-hit-rate", "0.5"])
    assert code == 2
    assert "--min-hit-rate" in capsys.readouterr().err


def test_min_hit_rate_passes_two_turn(tmp_path, capsys):
    payloads = [
        openai_payload(system=LONG_TEXT, messages=[{"role": "user", "content": "one"}]),
        openai_payload(
            system=LONG_TEXT,
            messages=[
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "ok"},
            ],
        ),
    ]
    path = write_jsonl(tmp_path, payloads)
    simulation = json.loads(
        _run_json(["simulate", str(path), "--format", "json", "--min-hit-rate", "0.3"])
    )
    assert simulation["simulation"]["totals"]["hit_rate"] >= 0.3


def _run_json(args):
    import contextlib

    buffer = StringIO()
    with contextlib.redirect_stdout(buffer):
        code = main(args)
    assert code == 0
    return buffer.getvalue()


def test_missing_file_exits_3(capsys):
    assert main(["analyze", "/nonexistent/trace.json"]) == 3
    assert "cannot read" in capsys.readouterr().err


def test_invalid_pricing_file(tmp_path, capsys):
    trace = write_jsonl(tmp_path, [openai_payload()])
    pricing = tmp_path / "prices.json"
    pricing.write_text("nope", encoding="utf-8")
    assert main(["analyze", str(trace), "--pricing", str(pricing)]) == 3
    assert "invalid JSON" in capsys.readouterr().err


def test_custom_pricing_applied(tmp_path, capsys):
    trace = write_jsonl(tmp_path, [openai_payload(system="short")])
    pricing = tmp_path / "prices.json"
    pricing.write_text(json.dumps({"input": 99.0, "cached": 9.0, "write": 99.0}), encoding="utf-8")
    assert main(["analyze", str(trace), "--pricing", str(pricing), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["simulation"]["price_per_million"]["input"] == 99.0


def test_stdin_input(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", StringIO(json.dumps(openai_payload())))
    assert main(["analyze", "-", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["input"]["path"] == "-"


def test_version_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "prompt-cache-lint" in capsys.readouterr().out


def test_no_command_shows_help(capsys):
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_provider_override(tmp_path, capsys):
    trace = write_jsonl(tmp_path, [openai_payload(system=LONG_TEXT)])
    assert main(["simulate", str(trace), "--provider", "anthropic", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["simulation"]["provider"] == "anthropic"


def test_model_override(tmp_path, capsys):
    trace = write_jsonl(tmp_path, [openai_payload()])
    assert main(["simulate", str(trace), "--model", "gpt-4.1", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["simulation"]["model"] == "gpt-4.1"


def test_min_cache_tokens_disables_cache(tmp_path, capsys):
    trace = write_jsonl(tmp_path, [openai_payload(system=LONG_TEXT)] * 2)
    assert main(
        ["simulate", str(trace), "--min-cache-tokens", "100000", "--format", "json"]
    ) == 0
    data = json.loads(capsys.readouterr().out)
    assert not data["simulation"]["turns"][0]["cache_enabled"]


def test_gate_failure_keeps_stdout_json(tmp_path, capsys):
    trace = write_jsonl(tmp_path, [openai_payload(system="Current date: 2026-12-07")])
    code = main(["analyze", str(trace), "--format", "json", "--fail-on-error"])
    captured = capsys.readouterr()
    assert code == 2
    assert json.loads(captured.out)["summary"]["error"] >= 1
    assert "gate failed" in captured.err


def test_examples_analyze(capsys):
    for name in ("anthropic-trace-miss.jsonl", "openai-trace-good.json"):
        path = EXAMPLES / name
        assert path.exists()
        assert main(["analyze", str(path)]) == 0
        capsys.readouterr()


def test_examples_simulate_json(capsys):
    assert main(["simulate", str(EXAMPLES / "openai-trace-good.json"), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["simulation"]["totals"]["hit_rate"] > 0.5
