"""Rule-based linting for prompt-cache friendliness (PCL001-PCL008)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .analysis import prefix_tokens as estimate_prefix_tokens
from .models import Finding, Turn, canonical, count_by_severity, sort_findings
from .tokens import common_prefix_tokens

ISO_PATTERN = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
)
UUID_PATTERN = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
ID_PATTERN = re.compile(
    r"\b(?:request|req|session|sess|trace|conversation|run|job)[ _-]?id\b"
    r"\s*[:=#]?\s*['\"]?[A-Za-z0-9_.:-]{6,}",
    re.IGNORECASE,
)
EPOCH_PATTERN = re.compile(
    r"\b(?:unix|epoch)[ _-]?(?:time|ts|timestamp)?\b\s*[:=]?\s*1[5-9]\d{8}\b",
    re.IGNORECASE,
)
CLOCK_PATTERN = re.compile(
    r"\b(?:current|today'?s?|as of)\b[^.\n]{0,40}?"
    r"(?:\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}:\d{2}\b)",
    re.IGNORECASE,
)

DYNAMIC_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("an ISO 8601 timestamp", ISO_PATTERN),
    ("a current date/time phrase", CLOCK_PATTERN),
    ("a UUID", UUID_PATTERN),
    ("a request/session id", ID_PATTERN),
    ("a Unix epoch timestamp", EPOCH_PATTERN),
)

METADATA_ID_KEYS = (
    "request_id",
    "session_id",
    "trace_id",
    "conversation_id",
    "run_id",
    "job_id",
)


@dataclass
class LintOptions:
    min_cache_tokens: int = 1024
    max_breakpoints: int = 4
    reversed_static_chars: int = 200
    lcp_drop_ratio: float = 0.5


@dataclass
class DynamicMatch:
    kind: str
    text: str
    start: int
    end: int


def find_dynamic_matches(text: str) -> List[DynamicMatch]:
    """Find timestamps, UUIDs, ids and similar per-request values in ``text``."""
    if not text:
        return []
    matches: List[DynamicMatch] = []
    spans: List[Tuple[int, int]] = []
    for kind, pattern in DYNAMIC_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            if start == end:
                continue
            if any(not (end <= kept_start or start >= kept_end) for kept_start, kept_end in spans):
                continue
            matches.append(DynamicMatch(kind=kind, text=match.group(0), start=start, end=end))
            spans.append((start, end))
    matches.sort(key=lambda item: item.start)
    return matches


def _truncate(text: str, limit: int = 48) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 3] + "..."


def _rule_dynamic_prefix(turn: Turn) -> List[Finding]:
    findings: List[Finding] = []
    blocks: List[Tuple[str, str]] = []
    if turn.system_text:
        blocks.append(("system prompt", turn.system_text))
    if turn.messages:
        first = turn.messages[0]
        blocks.append((f"message 1 ({first.role})", first.text))
    for tool in turn.tools:
        if tool.description:
            blocks.append((f"tool '{tool.name}' description", tool.description))

    for label, text in blocks:
        matches = find_dynamic_matches(text)
        if not matches:
            continue
        first = matches[0]
        message = f"{label} contains {first.kind} '{_truncate(first.text)}'"
        if len(matches) > 1:
            message += f" (+{len(matches) - 1} more dynamic value(s))"
        findings.append(Finding("PCL001", turn.index + 1, message))

    for key in METADATA_ID_KEYS:
        value = turn.metadata.get(key)
        if value not in (None, ""):
            findings.append(
                Finding(
                    "PCL001",
                    turn.index + 1,
                    f"metadata.{key} carries a per-request value '{_truncate(str(value), 32)}'",
                )
            )
    return findings


def _rule_tool_drift(turns: Sequence[Turn]) -> List[Finding]:
    findings: List[Finding] = []
    for previous, current in zip(turns, turns[1:]):
        previous_names = previous.tool_names()
        current_names = current.tool_names()
        if not previous_names and not current_names:
            continue
        if set(previous_names) != set(current_names):
            added = [name for name in current_names if name not in previous_names]
            removed = [name for name in previous_names if name not in current_names]
            detail = []
            if added:
                detail.append("added: " + ", ".join(added))
            if removed:
                detail.append("removed: " + ", ".join(removed))
            findings.append(
                Finding(
                    "PCL002",
                    current.index + 1,
                    "tool set changed between turn "
                    f"{previous.index + 1} and turn {current.index + 1} "
                    f"({'; '.join(detail)})",
                )
            )
        elif previous_names != current_names:
            findings.append(
                Finding(
                    "PCL002",
                    current.index + 1,
                    "tool order changed between turn "
                    f"{previous.index + 1} and turn {current.index + 1} "
                    f"({', '.join(previous_names)} -> {', '.join(current_names)})",
                )
            )

        previous_tools = {tool.name: tool for tool in previous.tools}
        for tool in current.tools:
            before = previous_tools.get(tool.name)
            if before is None:
                continue
            if canonical(before.raw) != canonical(tool.raw):
                findings.append(
                    Finding(
                        "PCL002",
                        current.index + 1,
                        f"tool '{tool.name}' definition changed between turn "
                        f"{previous.index + 1} and turn {current.index + 1}",
                    )
                )
    return findings


def _rule_system_drift(turns: Sequence[Turn]) -> List[Finding]:
    findings: List[Finding] = []
    for previous, current in zip(turns, turns[1:]):
        if previous.system_text == current.system_text:
            continue
        if " ".join(previous.system_text.split()) == " ".join(current.system_text.split()):
            findings.append(
                Finding(
                    "PCL003",
                    current.index + 1,
                    "system prompt whitespace changed between turn "
                    f"{previous.index + 1} and turn {current.index + 1} "
                    "(still changes the tokenized prefix)",
                    severity="warning",
                )
            )
        else:
            findings.append(
                Finding(
                    "PCL003",
                    current.index + 1,
                    "system prompt text changed between turn "
                    f"{previous.index + 1} and turn {current.index + 1}",
                )
            )
    return findings


def _rule_unstable_serialization(turns: Sequence[Turn]) -> List[Finding]:
    findings: List[Finding] = []
    for previous, current in zip(turns, turns[1:]):
        previous_tools = {tool.name: tool for tool in previous.tools}
        for tool in current.tools:
            before = previous_tools.get(tool.name)
            if before is None:
                continue
            if canonical(before.raw) != canonical(tool.raw):
                continue
            if before.key_signature() != tool.key_signature():
                findings.append(
                    Finding(
                        "PCL004",
                        current.index + 1,
                        f"tool '{tool.name}' content is identical but its JSON key order "
                        f"changed between turn {previous.index + 1} and turn "
                        f"{current.index + 1}",
                    )
                )

        before_payload = previous.payload if isinstance(previous.payload, dict) else {}
        current_payload = current.payload if isinstance(current.payload, dict) else {}
        before_system = before_payload.get("system")
        current_system = current_payload.get("system")
        if (
            before_system is not None
            and current_system is not None
            and canonical(before_system) == canonical(current_system)
            and _signature(before_system) != _signature(current_system)
        ):
            findings.append(
                Finding(
                    "PCL004",
                    current.index + 1,
                    "system blocks are identical but their JSON key order changed between "
                    f"turn {previous.index + 1} and turn {current.index + 1}",
                )
            )
    return findings


def _signature(value: Any) -> Tuple[str, ...]:
    from .models import key_signature

    return key_signature(value)


def _rule_anthropic_breakpoints(turn: Turn, options: LintOptions) -> List[Finding]:
    if turn.provider != "anthropic":
        return []
    prefix = estimate_prefix_tokens(turn)
    breakpoints = turn.cache_breakpoints
    findings: List[Finding] = []
    if breakpoints == 0:
        detail = ""
        if prefix < options.min_cache_tokens:
            detail = (
                f"the prefix is also only ~{prefix} tokens, below the "
                f"{options.min_cache_tokens}-token minimum"
            )
        findings.append(
            Finding(
                "PCL005",
                turn.index + 1,
                "no cache_control breakpoint: Anthropic will not cache this prefix "
                f"(~{prefix} tokens)",
                detail=detail,
            )
        )
    elif breakpoints > options.max_breakpoints:
        findings.append(
            Finding(
                "PCL005",
                turn.index + 1,
                f"{breakpoints} cache_control breakpoints exceed the maximum of "
                f"{options.max_breakpoints}",
                severity="error",
            )
        )
    elif prefix < options.min_cache_tokens:
        findings.append(
            Finding(
                "PCL005",
                turn.index + 1,
                f"cacheable prefix is ~{prefix} tokens, below the "
                f"{options.min_cache_tokens}-token minimum: the breakpoints will not cache",
            )
        )
    return findings


def _rule_openai_min_prefix(turn: Turn, options: LintOptions) -> List[Finding]:
    if turn.provider != "openai":
        return []
    prefix = estimate_prefix_tokens(turn)
    if prefix >= options.min_cache_tokens:
        return []
    return [
        Finding(
            "PCL006",
            turn.index + 1,
            f"prefix is ~{prefix} tokens, below OpenAI's {options.min_cache_tokens}-token "
            "automatic cache minimum; keep stable context earlier or accept no cache hits",
        )
    ]


def _rule_reversed_layout(turn: Turn, options: LintOptions) -> List[Finding]:
    segments = turn.segments()
    if not segments:
        return []
    first_dynamic: Optional[int] = None
    for position, (_, text) in enumerate(segments):
        if find_dynamic_matches(text):
            first_dynamic = position
            break
    if first_dynamic is None:
        return []

    label, text = segments[first_dynamic]
    matches = find_dynamic_matches(text)
    if matches:
        last_end = max(match.end for match in matches)
        trailing = len(text) - last_end
        if trailing >= options.reversed_static_chars:
            return [
                Finding(
                    "PCL007",
                    turn.index + 1,
                    f"{trailing} characters of stable text follow a dynamic value inside "
                    f"the {label}",
                    detail="put the stable instructions first and the variable part last",
                )
            ]

    for position in range(first_dynamic + 1, len(segments)):
        later_label, later_text = segments[position]
        if len(later_text) < options.reversed_static_chars:
            continue
        if find_dynamic_matches(later_text):
            continue
        return [
            Finding(
                "PCL007",
                turn.index + 1,
                f"{later_label} ({len(later_text)} chars of stable text) is placed after "
                f"the {label}, which contains a dynamic value",
                detail="stable content should come before variable content to stay cacheable",
            )
        ]
    return []


def _rule_lcp_drop(turns: Sequence[Turn], options: LintOptions) -> List[Finding]:
    if len(turns) < 3:
        return []
    texts = [turn.full_text() for turn in turns]
    lcps = [
        common_prefix_tokens(texts[position], texts[position + 1])
        for position in range(len(texts) - 1)
    ]
    findings: List[Finding] = []
    for position in range(1, len(lcps)):
        previous_lcp = lcps[position - 1]
        current_lcp = lcps[position]
        if previous_lcp < options.min_cache_tokens:
            continue
        if current_lcp >= previous_lcp * options.lcp_drop_ratio:
            continue
        findings.append(
            Finding(
                "PCL008",
                turns[position + 1].index + 1,
                f"shared prefix with the previous turn collapses from ~{previous_lcp} to "
                f"~{current_lcp} tokens at turn {turns[position + 1].index + 1}; "
                "an early change invalidated the cache",
                detail="pin or move the changed content after the cached block",
            )
        )
    return findings


def lint_turns(turns: Sequence[Turn], options: Optional[LintOptions] = None) -> List[Finding]:
    """Run every rule over a trace and return sorted findings."""
    options = options or LintOptions()
    findings: List[Finding] = []
    for turn in turns:
        findings.extend(_rule_dynamic_prefix(turn))
        findings.extend(_rule_anthropic_breakpoints(turn, options))
        findings.extend(_rule_openai_min_prefix(turn, options))
        findings.extend(_rule_reversed_layout(turn, options))
    findings.extend(_rule_tool_drift(turns))
    findings.extend(_rule_system_drift(turns))
    findings.extend(_rule_unstable_serialization(turns))
    findings.extend(_rule_lcp_drop(turns, options))
    return sort_findings(findings)


def summarize(findings: Sequence[Finding]) -> Dict[str, int]:
    return count_by_severity(list(findings))


def has_errors(findings: Iterable[Finding]) -> bool:
    return any(finding.severity == "error" for finding in findings)


def finding_codes(findings: Iterable[Finding]) -> List[str]:
    return [finding.code for finding in findings]
