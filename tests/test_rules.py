"""Rule tests for PCL001-PCL008."""

from __future__ import annotations

from helpers import (
    LONG_TEXT,
    anthropic_payload,
    anthropic_tool,
    codes,
    findings_for,
    make_turns,
    openai_payload,
    tool,
)

from prompt_cache_lint.models import SUGGESTIONS
from prompt_cache_lint.rules import LintOptions, find_dynamic_matches, lint_turns


def lint(payloads, **options):
    return lint_turns(make_turns(payloads), LintOptions(**options) if options else None)


# --- PCL001 -----------------------------------------------------------------


def test_pcl001_iso_timestamp_in_system():
    findings = lint([openai_payload(system="Now: 2026-12-07T09:00:00Z")])
    assert "PCL001" in codes(findings)


def test_pcl001_current_date_phrase():
    findings = lint([openai_payload(system="Current date: 2026-12-07. Be helpful.")])
    assert "PCL001" in codes(findings)


def test_pcl001_uuid_in_first_message():
    payload = openai_payload(
        messages=[
            {"role": "user", "content": "trace 123e4567-e89b-12d3-a456-426614174000"}
        ]
    )
    findings = lint([payload])
    assert "PCL001" in codes(findings)


def test_pcl001_session_id_in_system():
    findings = lint([openai_payload(system="Use session_id: abc123def456 when calling tools.")])
    assert "PCL001" in codes(findings)


def test_pcl001_epoch_timestamp():
    findings = lint([openai_payload(system="unix time: 1765000000")])
    assert "PCL001" in codes(findings)


def test_pcl001_metadata_request_id():
    payload = openai_payload(system="stable")
    payload["metadata"] = {"request_id": "req-abcdef123456"}
    findings = lint([payload])
    assert "PCL001" in codes(findings)
    assert any("metadata.request_id" in finding.message for finding in findings)


def test_pcl001_tool_description():
    payload = openai_payload(
        system="stable",
        tools=[tool("clock", description="Returns the time at 2026-12-07T09:00:00Z")],
    )
    findings = lint([payload])
    assert "PCL001" in codes(findings)


def test_pcl001_clean_payload_has_no_finding():
    findings = lint([openai_payload(system="You are a careful assistant.")])
    assert "PCL001" not in codes(findings)


def test_pcl001_fixed_example_date_is_ignored():
    findings = lint([openai_payload(system="For example, order 2026-12-02 shipped late.")])
    assert "PCL001" not in codes(findings)


def test_find_dynamic_matches_returns_no_overlap():
    matches = find_dynamic_matches("Current date: 2026-12-07T09:00:00Z")
    kinds = [match.kind for match in matches]
    assert kinds == ["an ISO 8601 timestamp"]


def test_find_dynamic_matches_empty():
    assert find_dynamic_matches("") == []


# --- PCL002 -----------------------------------------------------------------


def test_pcl002_tool_order_change():
    payloads = [
        openai_payload(tools=[tool("alpha"), tool("beta")]),
        openai_payload(tools=[tool("beta"), tool("alpha")]),
    ]
    findings = lint(payloads)
    assert "PCL002" in codes(findings)


def test_pcl002_tool_schema_change():
    payloads = [
        openai_payload(tools=[tool("alpha", description="old")]),
        openai_payload(tools=[tool("alpha", description="new")]),
    ]
    findings = lint(payloads)
    assert "PCL002" in codes(findings)


def test_pcl002_tool_added():
    payloads = [
        openai_payload(tools=[tool("alpha")]),
        openai_payload(tools=[tool("alpha"), tool("beta")]),
    ]
    findings = lint(payloads)
    assert "PCL002" in codes(findings)


def test_pcl002_tool_removed():
    payloads = [
        openai_payload(tools=[tool("alpha"), tool("beta")]),
        openai_payload(tools=[tool("alpha")]),
    ]
    findings = lint(payloads)
    assert "PCL002" in codes(findings)


def test_pcl002_stable_tools_pass():
    payloads = [openai_payload(tools=[tool("alpha"), tool("beta")])] * 2
    assert "PCL002" not in codes(lint(payloads))


def test_pcl002_no_tools_in_either_turn():
    assert "PCL002" not in codes(lint([openai_payload(), openai_payload()]))


def test_pcl002_single_turn_has_no_finding():
    assert "PCL002" not in codes(lint([openai_payload(tools=[tool("alpha")])]))


def test_pcl002_anthropic_tools():
    payloads = [
        anthropic_payload(tools=[anthropic_tool("alpha"), anthropic_tool("beta")]),
        anthropic_payload(tools=[anthropic_tool("beta"), anthropic_tool("alpha")]),
    ]
    assert "PCL002" in codes(lint(payloads))


# --- PCL003 -----------------------------------------------------------------


def test_pcl003_system_text_change():
    payloads = [openai_payload(system="version one"), openai_payload(system="version two")]
    findings = lint(payloads)
    assert "PCL003" in codes(findings)


def test_pcl003_whitespace_change_is_warning():
    payloads = [openai_payload(system="a b"), openai_payload(system="a  b")]
    findings = findings_for(lint(payloads), "PCL003")
    assert findings and findings[0].severity == "warning"


def test_pcl003_content_change_is_error():
    payloads = [openai_payload(system="alpha"), openai_payload(system="beta")]
    findings = findings_for(lint(payloads), "PCL003")
    assert findings and findings[0].severity == "error"


def test_pcl003_stable_system_passes():
    assert "PCL003" not in codes(lint([openai_payload(system="same")] * 2))


def test_pcl003_reports_turn_number():
    payloads = [
        openai_payload(system="one"),
        openai_payload(system="two"),
        openai_payload(system="three"),
    ]
    findings = findings_for(lint(payloads), "PCL003")
    assert [finding.turn for finding in findings] == [2, 3]


# --- PCL004 -----------------------------------------------------------------


def test_pcl004_tool_key_order_change():
    first = {"type": "function", "function": {"name": "alpha", "description": "d"}}
    second = {"function": {"description": "d", "name": "alpha"}, "type": "function"}
    findings = lint([openai_payload(tools=[first]), openai_payload(tools=[second])])
    assert "PCL004" in codes(findings)


def test_pcl004_schema_key_order_change():
    first = {
        "type": "function",
        "function": {
            "name": "a",
            "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
        },
    }
    second = {
        "type": "function",
        "function": {
            "name": "a",
            "parameters": {"properties": {"x": {"type": "string"}}, "type": "object"},
        },
    }
    findings = lint([openai_payload(tools=[first]), openai_payload(tools=[second])])
    assert "PCL004" in codes(findings)


def test_pcl004_system_block_key_order_change():
    payloads = [
        anthropic_payload(system=[{"type": "text", "text": "sys"}]),
        anthropic_payload(system=[{"text": "sys", "type": "text"}]),
    ]
    assert "PCL004" in codes(lint(payloads))


def test_pcl004_stable_key_order_passes():
    payloads = [openai_payload(tools=[tool("alpha")])] * 2
    assert "PCL004" not in codes(lint(payloads))


def test_pcl004_different_content_is_not_pcl004():
    payloads = [
        openai_payload(tools=[tool("alpha", description="one")]),
        openai_payload(tools=[tool("alpha", description="two")]),
    ]
    assert "PCL004" not in codes(lint(payloads))


# --- PCL005 -----------------------------------------------------------------


def test_pcl005_missing_breakpoints():
    findings = lint([anthropic_payload(system=LONG_TEXT)])
    matches = findings_for(findings, "PCL005")
    assert matches and matches[0].severity == "warning"
    assert "no cache_control" in matches[0].message


def test_pcl005_too_many_breakpoints():
    tools = [anthropic_tool(f"t{index}", cache_control=True) for index in range(5)]
    findings = lint([anthropic_payload(system="stable", tools=tools)])
    matches = findings_for(findings, "PCL005")
    assert matches and matches[0].severity == "error"
    assert "5 cache_control" in matches[0].message


def test_pcl005_one_breakpoint_large_prefix_passes():
    payload = anthropic_payload(system=LONG_TEXT, cache_control=True)
    assert "PCL005" not in codes(lint([payload]))


def test_pcl005_one_breakpoint_small_prefix_warns():
    payload = anthropic_payload(system="short", cache_control=True)
    matches = findings_for(lint([payload]), "PCL005")
    assert matches and "below the" in matches[0].message


def test_pcl005_ignores_openai():
    assert "PCL005" not in codes(lint([openai_payload(system="short")]))


def test_pcl005_small_prefix_detail():
    findings = findings_for(lint([anthropic_payload(system="short")]), "PCL005")
    assert "minimum" in findings[0].detail


# --- PCL006 -----------------------------------------------------------------


def test_pcl006_short_openai_prefix():
    findings = findings_for(lint([openai_payload(system="short")]), "PCL006")
    assert findings and findings[0].severity == "info"


def test_pcl006_large_openai_prefix_passes():
    assert "PCL006" not in codes(lint([openai_payload(system=LONG_TEXT)]))


def test_pcl006_ignores_anthropic():
    assert "PCL006" not in codes(lint([anthropic_payload(system="short")]))


def test_pcl006_respects_min_cache_tokens():
    payload = openai_payload(system=LONG_TEXT)
    assert "PCL006" in codes(lint([payload], min_cache_tokens=5000))


# --- PCL007 -----------------------------------------------------------------


def test_pcl007_dynamic_value_before_static_block():
    system = "Current date: 2026-12-07\n" + "x" * 300
    assert "PCL007" in codes(lint([openai_payload(system=system)]))


def test_pcl007_static_then_dynamic_is_fine():
    system = "x" * 300 + "\nCurrent date: 2026-12-07"
    assert "PCL007" not in codes(lint([openai_payload(system=system)]))


def test_pcl007_later_static_message():
    payload = openai_payload(
        system="Now: 2026-12-07T09:00:00Z",
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "user", "content": "y" * 300},
        ],
    )
    findings = findings_for(lint([payload]), "PCL007")
    assert findings and "message 2" in findings[0].message


def test_pcl007_no_dynamic_value_passes():
    assert "PCL007" not in codes(lint([openai_payload(system="stable " * 200)]))


def test_pcl007_respects_threshold():
    system = "Current date: 2026-12-07\n" + "x" * 300
    assert "PCL007" not in codes(lint([openai_payload(system=system)], reversed_static_chars=1000))


# --- PCL008 -----------------------------------------------------------------


def test_pcl008_prefix_collapse():
    long_prefix = "a" * 6000
    payloads = [
        openai_payload(system="", messages=[{"role": "user", "content": long_prefix}]),
        openai_payload(
            system="",
            messages=[
                {"role": "user", "content": long_prefix},
                {"role": "assistant", "content": "ok"},
            ],
        ),
        openai_payload(system="", messages=[{"role": "user", "content": "b" * 6000}]),
    ]
    findings = findings_for(lint(payloads), "PCL008")
    assert findings and findings[0].turn == 3


def test_pcl008_stable_prefix_passes():
    long_prefix = "a" * 6000
    payloads = [
        openai_payload(system="", messages=[{"role": "user", "content": long_prefix}]),
        openai_payload(
            system="",
            messages=[
                {"role": "user", "content": long_prefix},
                {"role": "assistant", "content": "ok"},
            ],
        ),
        openai_payload(
            system="",
            messages=[
                {"role": "user", "content": long_prefix},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "next"},
            ],
        ),
    ]
    assert "PCL008" not in codes(lint(payloads))


def test_pcl008_needs_three_turns():
    payloads = [openai_payload(), openai_payload()]
    assert "PCL008" not in codes(lint(payloads))


def test_pcl008_short_prefix_not_reported():
    payloads = [
        openai_payload(system="", messages=[{"role": "user", "content": "a" * 100}]),
        openai_payload(
            system="",
            messages=[
                {"role": "user", "content": "a" * 100},
                {"role": "assistant", "content": "b"},
            ],
        ),
        openai_payload(system="", messages=[{"role": "user", "content": "c" * 100}]),
    ]
    assert "PCL008" not in codes(lint(payloads))


# --- summary helpers --------------------------------------------------------


def test_findings_are_sorted_by_turn_then_severity():
    payloads = [
        openai_payload(system="Current date: 2026-12-07"),
        openai_payload(system="Current date: 2026-12-08"),
    ]
    findings = lint(payloads)
    turns = [finding.turn for finding in findings]
    assert turns == sorted(turns)


def test_every_rule_has_a_suggestion():
    for code in ("PCL001", "PCL002", "PCL003", "PCL004", "PCL005", "PCL006", "PCL007", "PCL008"):
        assert code in SUGGESTIONS


def test_clean_trace_has_no_errors():
    findings = lint([openai_payload(system=LONG_TEXT)] * 3)
    assert not [finding for finding in findings if finding.severity == "error"]
