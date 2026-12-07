"""Shared builders for prompt-cache-lint tests."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from prompt_cache_lint.loaders import parse_turn

LONG_TEXT = (
    "This is a stable policy block that is repeated on every request. "
    "It exists so the prefix is large enough for provider caching to engage. "
) * 40


def long_text_guard() -> str:
    return LONG_TEXT


def tool(name: str, description: str = "A tool.", schema: Optional[Dict[str, Any]] = None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": schema or {"type": "object", "properties": {}},
        },
    }


def anthropic_tool(name: str, description: str = "A tool.", cache_control: bool = False):
    definition = {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": {}},
    }
    if cache_control:
        definition["cache_control"] = {"type": "ephemeral"}
    return definition


def openai_payload(
    system: Optional[str] = "You are a helpful assistant.",
    messages: Optional[List[Dict[str, Any]]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    model: str = "gpt-4o-mini",
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"model": model, "messages": []}
    if system is not None:
        payload["messages"].append({"role": "system", "content": system})
    payload["messages"].extend(messages or [{"role": "user", "content": "Hello"}])
    if tools is not None:
        payload["tools"] = tools
    return payload


def anthropic_payload(
    system: Any = "You are a helpful assistant.",
    messages: Optional[List[Dict[str, Any]]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    model: str = "claude-sonnet-4",
    cache_control: bool = False,
    max_tokens: int = 512,
) -> Dict[str, Any]:
    if cache_control and isinstance(system, str):
        system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    payload: Dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": messages or [{"role": "user", "content": "Hello"}],
    }
    if tools is not None:
        payload["tools"] = tools
    return payload


def make_turns(payloads: List[Dict[str, Any]], provider: Optional[str] = None):
    return [
        parse_turn(payload, index, f"source-{index}", provider=provider)
        for index, payload in enumerate(payloads)
    ]


def codes(findings) -> List[str]:
    return [finding.code for finding in findings]


def findings_for(findings, code: str):
    return [finding for finding in findings if finding.code == code]
