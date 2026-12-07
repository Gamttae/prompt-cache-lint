"""Loader tests: formats, provider detection and normalization."""

from __future__ import annotations

import gzip
import json

import pytest
from helpers import anthropic_payload, long_text_guard, openai_payload

from prompt_cache_lint.loaders import (
    InputError,
    detect_provider,
    load_payloads,
    load_turns,
    parse_turn,
    text_of_content,
)


def test_text_of_content_string():
    assert text_of_content("hello") == "hello"


def test_text_of_content_blocks():
    content = [
        {"type": "text", "text": "first"},
        {"type": "tool_result", "content": "second"},
        {"type": "image", "source": {}},
    ]
    assert text_of_content(content) == "first\nsecond"


def test_text_of_content_none():
    assert text_of_content(None) == ""


def test_text_of_content_nested_dict():
    assert text_of_content({"text": "nested"}) == "nested"


def test_detect_openai_chat():
    assert detect_provider(openai_payload()) == "openai.chat"


def test_detect_openai_responses():
    payload = {"model": "gpt-4.1", "input": "hello", "instructions": "be nice"}
    assert detect_provider(payload) == "openai.responses"


def test_detect_anthropic_with_system():
    assert detect_provider(anthropic_payload()) == "anthropic.messages"


def test_detect_anthropic_with_input_schema():
    payload = {
        "model": "claude-sonnet-4",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"name": "x", "input_schema": {"type": "object"}}],
    }
    assert detect_provider(payload) == "anthropic.messages"


def test_detect_gemini_contents():
    payload = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
    assert detect_provider(payload) == "gemini.generatecontent"


def test_detect_gemini_system_instruction():
    payload = {"systemInstruction": {"parts": [{"text": "hi"}]}, "contents": []}
    assert detect_provider(payload) == "gemini.generatecontent"


def test_detect_unknown_payload():
    with pytest.raises(InputError):
        detect_provider({"foo": "bar"})


def test_parse_openai_system_and_messages():
    payload = openai_payload(
        system="be strict",
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
    )
    turn = parse_turn(payload, 0, "src")
    assert turn.provider == "openai"
    assert turn.api == "openai.chat"
    assert turn.system_text == "be strict"
    assert [message.text for message in turn.messages] == ["hi", "hello"]
    assert turn.messages[0].role == "user"


def test_parse_developer_role_is_system():
    payload = {
        "model": "gpt-4.1",
        "messages": [
            {"role": "developer", "content": "dev instructions"},
            {"role": "user", "content": "hi"},
        ],
    }
    turn = parse_turn(payload, 0, "src")
    assert turn.system_text == "dev instructions"
    assert len(turn.messages) == 1


def test_parse_openai_content_parts():
    payload = openai_payload(
        messages=[{"role": "user", "content": [{"type": "text", "text": "part one"}]}]
    )
    turn = parse_turn(payload, 0, "src")
    assert turn.messages[0].text == "part one"


def test_parse_openai_tools():
    payload = openai_payload(
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "find things",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
    )
    turn = parse_turn(payload, 0, "src")
    assert turn.tool_names() == ["lookup"]
    assert turn.tools[0].description == "find things"
    assert turn.tools[0].schema == {"type": "object", "properties": {}}


def test_parse_openai_tool_without_schema():
    payload = openai_payload(tools=[{"type": "function", "function": {"name": "lookup"}}])
    turn = parse_turn(payload, 0, "src")
    assert turn.tools[0].schema is None


def test_parse_responses_input():
    payload = {
        "model": "gpt-4.1",
        "instructions": "answer briefly",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "hey"}]}],
    }
    turn = parse_turn(payload, 0, "src")
    assert turn.api == "openai.responses"
    assert turn.system_text == "answer briefly"
    assert turn.messages[0].text == "hey"


def test_parse_responses_string_input():
    turn = parse_turn({"model": "gpt-4.1", "input": "just text"}, 0, "src")
    assert turn.messages[0].text == "just text"


def test_parse_anthropic_system_blocks():
    payload = anthropic_payload(
        system=[{"type": "text", "text": "block one"}, {"type": "text", "text": "block two"}]
    )
    turn = parse_turn(payload, 0, "src")
    assert turn.system_text == "block one\nblock two"
    assert turn.api == "anthropic.messages"


def test_parse_anthropic_tools_and_cache_control():
    payload = anthropic_payload(
        system=[{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
        tools=[{"name": "lookup", "input_schema": {"type": "object"}}],
    )
    turn = parse_turn(payload, 0, "src")
    assert turn.tool_names() == ["lookup"]
    assert turn.cache_breakpoints == 1


def test_parse_anthropic_tool_result_text():
    payload = anthropic_payload(
        messages=[
            {
                "role": "user",
                "content": [{"type": "tool_result", "content": [{"type": "text", "text": "42"}]}],
            }
        ]
    )
    turn = parse_turn(payload, 0, "src")
    assert turn.messages[0].text == "42"


def test_parse_gemini():
    payload = {
        "model": "gemini-2.5-flash",
        "systemInstruction": {"parts": [{"text": "be nice"}]},
        "contents": [
            {"role": "user", "parts": [{"text": "hello"}]},
            {"role": "model", "parts": [{"text": "hi"}]},
        ],
        "tools": [{"functionDeclarations": [{"name": "echo", "description": "echo"}]}],
    }
    turn = parse_turn(payload, 0, "src")
    assert turn.provider == "gemini"
    assert turn.system_text == "be nice"
    assert [message.text for message in turn.messages] == ["hello", "hi"]
    assert turn.tool_names() == ["echo"]


def test_parse_model_override():
    turn = parse_turn(openai_payload(), 0, "src", model="custom-model")
    assert turn.model == "custom-model"


def test_parse_metadata():
    payload = openai_payload()
    payload["metadata"] = {"request_id": "req-123456"}
    turn = parse_turn(payload, 0, "src")
    assert turn.metadata["request_id"] == "req-123456"


def test_parse_rejects_non_object():
    with pytest.raises(InputError):
        parse_turn([], 0, "src")


def test_load_json_single(tmp_path):
    path = tmp_path / "one.json"
    path.write_text(json.dumps(openai_payload()), encoding="utf-8")
    turns = load_turns(str(path))
    assert len(turns) == 1
    assert turns[0].source == str(path)


def test_load_json_array(tmp_path):
    path = tmp_path / "many.json"
    path.write_text(json.dumps([openai_payload(), openai_payload()]), encoding="utf-8")
    assert len(load_turns(str(path))) == 2


def test_load_json_wrapper_requests(tmp_path):
    path = tmp_path / "wrapped.json"
    path.write_text(json.dumps({"requests": [openai_payload()]}), encoding="utf-8")
    assert len(load_turns(str(path))) == 1


def test_load_json_wrapper_turns(tmp_path):
    path = tmp_path / "wrapped.json"
    path.write_text(json.dumps({"turns": [openai_payload(), openai_payload()]}), encoding="utf-8")
    assert len(load_turns(str(path))) == 2


def test_load_jsonl(tmp_path):
    path = tmp_path / "trace.jsonl"
    lines = [json.dumps(openai_payload()), json.dumps(openai_payload())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    turns = load_turns(str(path))
    assert len(turns) == 2
    assert turns[1].source.endswith(":2")


def test_load_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps(openai_payload()) + "\n\n", encoding="utf-8")
    assert len(load_turns(str(path))) == 1


def test_load_jsonl_gz(tmp_path):
    path = tmp_path / "trace.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(openai_payload()) + "\n")
        handle.write(json.dumps(openai_payload()) + "\n")
    assert len(load_turns(str(path))) == 2


def test_load_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(InputError):
        load_payloads(str(path))


def test_load_invalid_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(InputError):
        load_payloads(str(path))


def test_load_invalid_jsonl_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{}\n{oops\n", encoding="utf-8")
    with pytest.raises(InputError):
        load_payloads(str(path))


def test_load_missing_file():
    with pytest.raises(InputError):
        load_payloads("/nonexistent/file.json")


def test_load_scalar_json(tmp_path):
    path = tmp_path / "scalar.json"
    path.write_text("42", encoding="utf-8")
    with pytest.raises(InputError):
        load_payloads(str(path))


def test_load_stdin(monkeypatch, tmp_path):
    import sys
    from io import StringIO

    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps(openai_payload())))
    assert len(load_turns("-")) == 1


def test_load_provider_override(tmp_path):
    path = tmp_path / "one.json"
    path.write_text(json.dumps(openai_payload()), encoding="utf-8")
    turn = load_turns(str(path), provider="anthropic")[0]
    assert turn.provider == "anthropic"
    assert turn.api == "openai.chat"  # the wire format is still detected


def test_long_text_guard_helper():
    assert len(long_text_guard()) > 4000
