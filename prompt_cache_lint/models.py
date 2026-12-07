"""Shared data structures for prompt-cache-lint."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

RULE_INFO: Dict[str, Dict[str, str]] = {
    "PCL001": {
        "name": "dynamic-prefix",
        "severity": "error",
        "summary": "dynamic value (timestamp, UUID, session/request id) inside the static prefix",
    },
    "PCL002": {
        "name": "tool-drift",
        "severity": "error",
        "summary": "tool order or tool schema changed between turns",
    },
    "PCL003": {
        "name": "system-drift",
        "severity": "error",
        "summary": "system prompt text changed between turns",
    },
    "PCL004": {
        "name": "unstable-serialization",
        "severity": "warning",
        "summary": "same content serialized with a different key order between turns",
    },
    "PCL005": {
        "name": "anthropic-breakpoints",
        "severity": "warning",
        "summary": "Anthropic cache_control breakpoints missing, too many, or too small",

    },
    "PCL006": {
        "name": "openai-min-prefix",
        "severity": "info",
        "summary": "OpenAI prefix is below the 1024-token automatic cache minimum",
    },
    "PCL007": {
        "name": "reversed-layout",
        "severity": "warning",
        "summary": "stable content placed after a dynamic value (cache-unfriendly ordering)",
    },
    "PCL008": {
        "name": "lcp-drop",
        "severity": "warning",
        "summary": "shared prefix length collapses between turns",
    },
}

SEVERITY_RANK = {"error": 0, "warning": 1, "info": 2}

SEVERITY_LABEL = {"error": "ERROR", "warning": "WARNING", "info": "INFO"}

SUGGESTIONS = {
    "PCL001": (
        "move the timestamp/UUID/session id out of the system prompt and static prefix; "
        "pass it in the final user message or a separate request field"
    ),
    "PCL002": (
        "sort tools by name once at startup and keep their schemas frozen; "
        "adding or reordering tools invalidates every cached prefix"
    ),
    "PCL003": "freeze the system prompt text; version it explicitly instead of editing it in place",
    "PCL004": (
        "serialize tool schemas and system blocks with sorted keys (canonical JSON) "
        "so the bytes sent are stable"
    ),
    "PCL005": (
        "put cache_control on the last static block (at most 4 breakpoints) and keep "
        "the cached prefix at or above the 1024-token minimum"
    ),
    "PCL006": (
        "keep stable context earlier and grow the prefix to >=1024 tokens, or accept "
        "that OpenAI will not cache it"
    ),
    "PCL007": "put stable instructions first and the variable part last",
    "PCL008": (
        "something early in the prefix changed at this turn; pin it, or move it after "
        "the cached block"
    ),
}

PROVIDER_LABELS = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "gemini": "Gemini",
}


def canonical(value: Any) -> Any:
    """Return ``value`` with every dict key sorted recursively (lists keep order)."""
    if isinstance(value, dict):
        return {key: canonical(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [canonical(item) for item in value]
    return value


def key_signature(
    value: Any,
    prefix: str = "",
    depth: int = 0,
    out: Optional[List[str]] = None,
    max_paths: int = 400,
) -> Tuple[str, ...]:
    """Collect dict key paths in insertion order, to detect unstable serialization."""
    if out is None:
        out = []
    if len(out) >= max_paths or depth > 8:
        return tuple(out)
    if isinstance(value, dict):
        for key, item in value.items():
            path = prefix + "/" + str(key)
            out.append(path)
            if len(out) >= max_paths:
                break
            if isinstance(item, (dict, list)):
                key_signature(item, path, depth + 1, out, max_paths)
    elif isinstance(value, list):
        for item in value[:8]:
            if isinstance(item, (dict, list)):
                key_signature(item, prefix + "[]", depth + 1, out, max_paths)
    return tuple(out)


@dataclass
class Tool:
    """One tool definition, normalized across providers."""

    name: str
    description: str = ""
    schema: Optional[Dict[str, Any]] = None
    cache_control: int = 0
    raw: Any = None

    def stable_json(self) -> str:
        source = self.raw
        if source is None:
            source = {
                "name": self.name,
                "description": self.description,
                "schema": self.schema,
            }
        return json.dumps(
            canonical(source), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )

    def key_signature(self) -> Tuple[str, ...]:
        source = self.raw if self.raw is not None else self.schema
        return key_signature(source)


@dataclass
class Message:
    """One chat message with its text flattened out of provider block formats."""

    role: str
    text: str
    cache_control: int = 0
    raw: Any = None


@dataclass
class Turn:
    """A single request payload, normalized."""

    index: int
    provider: str
    api: str
    model: str
    system_text: str = ""
    tools: List[Tool] = field(default_factory=list)
    messages: List[Message] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    payload: Any = None
    source: str = ""
    cache_breakpoints: int = 0

    def tool_names(self) -> List[str]:
        return [tool.name for tool in self.tools]

    def tools_text(self) -> str:
        return "\n".join(tool.stable_json() for tool in self.tools)

    def full_text(self) -> str:
        """Everything that is sent as prompt text, in wire order."""
        parts = []
        if self.system_text:
            parts.append(self.system_text)
        if self.tools:
            parts.append(self.tools_text())
        for message in self.messages:
            parts.append(message.text)
        return "\n".join(parts)

    def segments(self) -> List[Tuple[str, str]]:
        """Named text blocks in wire order, used by ordering rules."""
        blocks: List[Tuple[str, str]] = []
        if self.system_text:
            blocks.append(("system", self.system_text))
        for position, message in enumerate(self.messages, start=1):
            blocks.append((f"message {position} ({message.role})", message.text))
        return blocks

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn": self.index + 1,
            "source": self.source,
            "provider": self.provider,
            "api": self.api,
            "model": self.model,
            "messages": len(self.messages),
            "tools": self.tool_names(),
            "cache_breakpoints": self.cache_breakpoints,
        }


@dataclass
class Finding:
    """One lint finding."""

    code: str
    turn: int
    message: str
    severity: Optional[str] = None
    detail: str = ""

    def __post_init__(self) -> None:
        if self.severity is None:
            self.severity = RULE_INFO[self.code]["severity"]

    @property
    def name(self) -> str:
        return RULE_INFO[self.code]["name"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "severity": self.severity,
            "turn": self.turn,
            "message": self.message,
            "detail": self.detail,
        }


def sort_findings(findings: List[Finding]) -> List[Finding]:
    return sorted(
        findings,
        key=lambda finding: (
            finding.turn,
            SEVERITY_RANK.get(finding.severity or "info", 9),
            finding.code,
        ),
    )


def count_by_severity(findings: List[Finding]) -> Dict[str, int]:
    counts = {"error": 0, "warning": 0, "info": 0}
    for finding in findings:
        severity = finding.severity or "info"
        counts[severity] = counts.get(severity, 0) + 1
    return counts
