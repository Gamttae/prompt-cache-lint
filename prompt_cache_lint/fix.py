"""Normalize tool definitions and produce fix recommendations."""

from __future__ import annotations

import gzip
import json
from typing import Any, Dict, List, Sequence, Tuple

from .models import Finding, Turn, canonical


def tool_name(tool: Any, api: str) -> str:
    if not isinstance(tool, dict):
        return ""
    if api == "anthropic.messages":
        return str(tool.get("name") or "")
    function = tool.get("function")
    if isinstance(function, dict):
        return str(function.get("name") or tool.get("name") or "")
    return str(tool.get("name") or "")


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=False, separators=(",", ":"))


def normalize_payload(payload: Dict[str, Any], api: str) -> Tuple[Dict[str, Any], List[str]]:
    """Return a copy of ``payload`` with tools sorted and key order canonicalized."""
    actions: List[str] = []
    tools = payload.get("tools")
    if api == "gemini.generatecontent":
        if not isinstance(tools, list) or not tools:
            return payload, actions
        normalized_groups: List[Any] = []
        declarations_count = 0
        changed = False
        for group in tools:
            if not isinstance(group, dict):
                normalized_groups.append(group)
                continue
            declarations = group.get("functionDeclarations")
            if not isinstance(declarations, list):
                normalized_groups.append(group)
                continue
            declarations_count += len(declarations)
            ordered = sorted(
                (canonical(item) for item in declarations),
                key=lambda item: (
                    item.get("name", "") if isinstance(item, dict) else "",
                    _json_text(item),
                ),
            )
            if _json_text(ordered) != _json_text(declarations):
                changed = True
                group = dict(group)
                group["functionDeclarations"] = ordered
            normalized_groups.append(group)
        if changed:
            normalized = dict(payload)
            normalized["tools"] = normalized_groups
            actions.append(
                f"sorted {declarations_count} function declaration(s) by name and "
                "canonicalized their JSON key order"
            )
            return normalized, actions
        return payload, actions

    if not isinstance(tools, list) or not tools:
        return payload, actions

    ordered_tools = sorted(
        tools,
        key=lambda item: (tool_name(item, api), _json_text(canonical(item))),
    )
    canonical_tools = [canonical(item) for item in ordered_tools]

    names_before = [tool_name(item, api) for item in tools]
    names_after = [tool_name(item, api) for item in ordered_tools]
    if names_before != names_after:
        actions.append(f"sorted {len(tools)} tool definition(s) by name")

    if _json_text(tools) != _json_text(canonical_tools):
        actions.append("canonicalized the JSON key order inside tool schemas")

    if not actions:
        return payload, actions
    normalized = dict(payload)
    normalized["tools"] = canonical_tools
    return normalized, actions


def normalize_trace(turns: Sequence[Turn]) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Normalize every turn; return deduplicated actions and new payloads."""
    actions: List[str] = []
    payloads: List[Dict[str, Any]] = []
    for turn in turns:
        if not isinstance(turn.payload, dict):
            payloads.append({})
            continue
        payload, turn_actions = normalize_payload(turn.payload, turn.api)
        payloads.append(payload)
        for action in turn_actions:
            if action not in actions:
                actions.append(action)
    return actions, payloads


def write_payloads(path: str, payloads: Sequence[Dict[str, Any]], source_path: str = "") -> None:
    """Write fixed payloads, matching the input's general shape."""
    lower = path.lower()
    is_gzip = lower.endswith(".gz")
    inner = lower[:-3] if is_gzip else lower
    is_jsonl = inner.endswith(".jsonl") or inner.endswith(".ndjson")
    if is_jsonl:
        text = "".join(json.dumps(payload, ensure_ascii=False) + "\n" for payload in payloads)
    elif len(payloads) == 1 and not source_path.lower().removesuffix(".gz").endswith(
        (".jsonl", ".ndjson")
    ):
        text = json.dumps(payloads[0], ensure_ascii=False, indent=2) + "\n"
    else:
        text = json.dumps(list(payloads), ensure_ascii=False, indent=2) + "\n"
    if is_gzip:
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(text)
    else:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)


def suggestions(
    findings: Sequence[Finding], suggestions_table: Dict[str, str]
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen = set()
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
                "suggestion": suggestions_table.get(finding.code, finding.message),
            }
        )
    return rows
