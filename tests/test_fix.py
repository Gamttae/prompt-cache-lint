"""Normalization and fix-output tests."""

from __future__ import annotations

import gzip
import json

from helpers import anthropic_payload, anthropic_tool, make_turns, openai_payload, tool

from prompt_cache_lint.fix import (
    normalize_payload,
    normalize_trace,
    suggestions,
    tool_name,
    write_payloads,
)
from prompt_cache_lint.models import Finding


def test_tool_name_openai():
    assert tool_name({"type": "function", "function": {"name": "alpha"}}, "openai.chat") == "alpha"


def test_tool_name_anthropic():
    assert tool_name({"name": "beta"}, "anthropic.messages") == "beta"


def test_tool_name_invalid():
    assert tool_name("nope", "openai.chat") == ""


def test_normalize_sorts_tools():
    payload = openai_payload(tools=[tool("zeta"), tool("alpha"), tool("middle")])
    normalized, actions = normalize_payload(payload, "openai.chat")
    names = [item["function"]["name"] for item in normalized["tools"]]
    assert names == ["alpha", "middle", "zeta"]
    assert any("sorted" in action for action in actions)


def test_normalize_canonicalizes_keys():
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "parameters": {"properties": {}, "type": "object"},
                    "name": "alpha",
                },
            }
        ],
    }
    normalized, actions = normalize_payload(payload, "openai.chat")
    assert any("canonicalized" in action for action in actions)
    keys = list(normalized["tools"][0]["function"].keys())
    assert keys == sorted(keys)


def test_normalize_already_canonical_has_no_actions():
    payload = openai_payload(tools=[tool("alpha")])
    normalized, actions = normalize_payload(payload, "openai.chat")
    assert actions
    again, second_actions = normalize_payload(normalized, "openai.chat")
    assert second_actions == []
    assert again == normalized


def test_normalize_without_tools():
    payload = openai_payload()
    normalized, actions = normalize_payload(payload, "openai.chat")
    assert actions == []
    assert normalized is payload


def test_normalize_gemini_declarations():
    payload = {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "tools": [
            {
                "functionDeclarations": [
                    {"name": "zeta", "parameters": {"type": "object", "properties": {}}},
                    {"name": "alpha", "parameters": {"type": "object", "properties": {}}},
                ]
            }
        ],
    }
    normalized, actions = normalize_payload(payload, "gemini.generatecontent")
    names = [item["name"] for item in normalized["tools"][0]["functionDeclarations"]]
    assert names == ["alpha", "zeta"]
    assert actions


def test_normalize_does_not_mutate_input():
    payload = openai_payload(tools=[tool("zeta"), tool("alpha")])
    original = json.dumps(payload)
    normalize_payload(payload, "openai.chat")
    assert json.dumps(payload) == original


def test_normalize_trace_dedupes_actions():
    payloads = [
        openai_payload(tools=[tool("zeta"), tool("alpha")]),
        openai_payload(tools=[tool("zeta"), tool("alpha")]),
    ]
    actions, normalized = normalize_trace(make_turns(payloads))
    assert len(actions) == len(set(actions))
    assert len(normalized) == 2


def test_normalize_trace_anthropic():
    payloads = [anthropic_payload(tools=[anthropic_tool("b"), anthropic_tool("a")])]
    _, normalized = normalize_trace(make_turns(payloads))
    names = [item["name"] for item in normalized[0]["tools"]]
    assert names == ["a", "b"]


def test_write_payloads_jsonl(tmp_path):
    path = tmp_path / "out.jsonl"
    write_payloads(str(path), [{"a": 1}, {"b": 2}])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [{"a": 1}, {"b": 2}]


def test_write_payloads_json_array(tmp_path):
    path = tmp_path / "out.json"
    write_payloads(str(path), [{"a": 1}, {"b": 2}])
    assert json.loads(path.read_text(encoding="utf-8")) == [{"a": 1}, {"b": 2}]


def test_write_payloads_single_json(tmp_path):
    path = tmp_path / "out.json"
    write_payloads(str(path), [{"a": 1}])
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}


def test_write_payloads_gzip(tmp_path):
    path = tmp_path / "out.jsonl.gz"
    write_payloads(str(path), [{"a": 1}])
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        assert json.loads(handle.readline()) == {"a": 1}


def test_suggestions_dedupe_and_lookup():
    findings = [
        Finding("PCL001", 1, "one"),
        Finding("PCL001", 1, "duplicate"),
        Finding("PCL002", 2, "two"),
    ]
    rows = suggestions(findings, {"PCL001": "fix one", "PCL002": "fix two"})
    assert len(rows) == 2
    assert rows[0]["suggestion"] == "fix one"
