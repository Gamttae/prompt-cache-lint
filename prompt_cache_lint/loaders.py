"""Read request payloads from .json, .jsonl and .jsonl.gz and normalize them."""

from __future__ import annotations

import gzip
import json
import sys
from typing import Any, Dict, List, Optional, Tuple

from .models import Message, Tool, Turn


class InputError(Exception):
    """Raised when an input file cannot be read or does not look like a request."""


def _read_text(path: str) -> str:
    try:
        if path == "-":
            return sys.stdin.read()
        if path.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                return handle.read()
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError as exc:
        raise InputError(f"cannot read {path}: {exc}") from exc


def text_of_content(content: Any) -> str:
    """Flatten provider content (string or block list) into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif block.get("type") == "tool_result":
                    parts.append(text_of_content(block.get("content")))
                elif isinstance(block.get("content"), (str, list)):
                    parts.append(text_of_content(block.get("content")))
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        return text_of_content(content.get("text"))
    return str(content)


def count_cache_control(value: Any) -> int:
    """Count ``cache_control`` markers anywhere in a payload."""
    if isinstance(value, dict):
        count = 1 if value.get("cache_control") else 0
        for item in value.values():
            count += count_cache_control(item)
        return count
    if isinstance(value, list):
        return sum(count_cache_control(item) for item in value)
    return 0


def detect_provider(payload: Dict[str, Any]) -> str:
    """Return ``openai.chat``, ``openai.responses``, ``anthropic.messages`` or a Gemini id."""
    if "contents" in payload or "systemInstruction" in payload or "system_instruction" in payload:
        return "gemini.generatecontent"
    tools = payload.get("tools") or []
    if isinstance(tools, list):
        for tool in tools:
            if isinstance(tool, dict) and "input_schema" in tool:
                return "anthropic.messages"
    if "system" in payload or "anthropic_version" in payload:
        return "anthropic.messages"
    if "input" in payload and "messages" not in payload:
        return "openai.responses"
    if "messages" in payload:
        return "openai.chat"
    if "instructions" in payload or "input" in payload:
        return "openai.responses"
    raise InputError(
        "cannot detect the request format: expected OpenAI chat/responses, "
        "Anthropic messages, or Gemini contents"
    )


def _provider_family(api: str) -> str:
    if api.startswith("openai."):
        return "openai"
    if api.startswith("anthropic."):
        return "anthropic"
    return "gemini"


def _openai_tool(tool: Any) -> Optional[Tool]:
    if not isinstance(tool, dict):
        return None
    function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = function.get("name") or tool.get("name") or ""
    description = function.get("description") or tool.get("description") or ""
    schema = function.get("parameters") or function.get("input_schema") or tool.get("parameters")
    if not name:
        return None
    return Tool(
        name=str(name),
        description=str(description),
        schema=schema if isinstance(schema, dict) else None,
        cache_control=count_cache_control(tool),
        raw=tool,
    )


def _anthropic_tool(tool: Any) -> Optional[Tool]:
    if not isinstance(tool, dict):
        return None
    name = tool.get("name") or ""
    if not name:
        return None
    schema = tool.get("input_schema") or tool.get("parameters")
    return Tool(
        name=str(name),
        description=str(tool.get("description") or ""),
        schema=schema if isinstance(schema, dict) else None,
        cache_control=count_cache_control(tool),
        raw=tool,
    )


def _gemini_tools(payload: Dict[str, Any]) -> List[Tool]:
    tools: List[Tool] = []
    groups = payload.get("tools") or []
    if not isinstance(groups, list):
        return tools
    for group in groups:
        if not isinstance(group, dict):
            continue
        declarations = group.get("functionDeclarations") or group.get("function_declarations") or []
        if isinstance(declarations, list):
            for declaration in declarations:
                if not isinstance(declaration, dict):
                    continue
                name = declaration.get("name") or ""
                if not name:
                    continue
                schema = declaration.get("parameters") or declaration.get("parametersJsonSchema")
                tools.append(
                    Tool(
                        name=str(name),
                        description=str(declaration.get("description") or ""),
                        schema=schema if isinstance(schema, dict) else None,
                        raw=declaration,
                    )
                )
    return tools


def _openai_chat_messages(payload: Dict[str, Any]) -> Tuple[str, List[Message]]:
    system_parts: List[str] = []
    messages: List[Message] = []
    raw_messages = payload.get("messages") or []
    if not isinstance(raw_messages, list):
        raise InputError("messages must be a list")
    for message in raw_messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user")
        text = text_of_content(message.get("content"))
        if role in ("system", "developer"):
            if text:
                system_parts.append(text)
        else:
            messages.append(
                Message(
                    role=role,
                    text=text,
                    cache_control=count_cache_control(message),
                    raw=message,
                )
            )
    return "\n\n".join(system_parts), messages


def _openai_responses_messages(payload: Dict[str, Any]) -> Tuple[str, List[Message]]:
    system_parts: List[str] = []
    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions:
        system_parts.append(instructions)
    messages: List[Message] = []
    raw_input = payload.get("input")
    if isinstance(raw_input, str):
        messages.append(Message(role="user", text=raw_input, raw=raw_input))
        return "\n\n".join(system_parts), messages
    if not isinstance(raw_input, list):
        return "\n\n".join(system_parts), messages
    for item in raw_input:
        if isinstance(item, str):
            messages.append(Message(role="user", text=item, raw=item))
            continue
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or item.get("type") or "user")
        text = text_of_content(item.get("content"))
        if not text and isinstance(item.get("text"), str):
            text = item["text"]
        if role in ("system", "developer"):
            if text:
                system_parts.append(text)
        else:
            messages.append(Message(role=role, text=text, raw=item))
    return "\n\n".join(system_parts), messages


def _anthropic_messages(payload: Dict[str, Any]) -> Tuple[str, List[Message]]:
    system_text = text_of_content(payload.get("system"))
    messages: List[Message] = []
    raw_messages = payload.get("messages") or []
    if not isinstance(raw_messages, list):
        raise InputError("messages must be a list")
    for message in raw_messages:
        if not isinstance(message, dict):
            continue
        messages.append(
            Message(
                role=str(message.get("role") or "user"),
                text=text_of_content(message.get("content")),
                cache_control=count_cache_control(message),
                raw=message,
            )
        )
    return system_text, messages


def _gemini_messages(payload: Dict[str, Any]) -> Tuple[str, List[Message]]:
    system_instruction = payload.get("systemInstruction") or payload.get("system_instruction")
    system_text = ""
    if isinstance(system_instruction, dict):
        system_text = text_of_content(system_instruction.get("parts"))
    elif isinstance(system_instruction, str):
        system_text = system_instruction
    messages: List[Message] = []
    contents = payload.get("contents") or []
    if isinstance(contents, list):
        for content in contents:
            if not isinstance(content, dict):
                continue
            messages.append(
                Message(
                    role=str(content.get("role") or "user"),
                    text=text_of_content(content.get("parts")),
                    raw=content,
                )
            )
    return system_text, messages


def parse_turn(
    payload: Any,
    index: int,
    source: str,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Turn:
    """Normalize one request payload into a :class:`Turn`."""
    if not isinstance(payload, dict):
        raise InputError(f"{source}: request payload must be a JSON object")
    api = detect_provider(payload)
    family = (provider or _provider_family(api)).lower()

    if api == "openai.chat":
        system_text, messages = _openai_chat_messages(payload)
        tools = [tool for tool in (_openai_tool(t) for t in payload.get("tools") or []) if tool]
    elif api == "openai.responses":
        system_text, messages = _openai_responses_messages(payload)
        tools = [tool for tool in (_openai_tool(t) for t in payload.get("tools") or []) if tool]
    elif api == "anthropic.messages":
        system_text, messages = _anthropic_messages(payload)
        tools = [
            tool for tool in (_anthropic_tool(t) for t in payload.get("tools") or []) if tool
        ]
    else:
        system_text, messages = _gemini_messages(payload)
        tools = _gemini_tools(payload)

    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}

    turn_model = model or payload.get("model") or payload.get("model_name") or "unknown"
    return Turn(
        index=index,
        provider=family,
        api=api,
        model=str(turn_model),
        system_text=system_text,
        tools=tools,
        messages=messages,
        metadata=metadata,
        payload=payload,
        source=source,
        cache_breakpoints=count_cache_control(payload),
    )


def load_payloads(path: str) -> List[Tuple[Any, str]]:
    """Read a file (or ``-``) and return ``(payload, source_label)`` pairs."""
    text = _read_text(path)
    if not text.strip():
        raise InputError(f"{path}: no requests found (file is empty)")
    stripped = path[:-3] if path.endswith(".gz") else path

    if stripped.endswith(".jsonl") or stripped.endswith(".ndjson"):
        payloads: List[Tuple[Any, str]] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                payloads.append((json.loads(line), f"{path}:{line_number}"))
            except json.JSONDecodeError as exc:
                raise InputError(f"{path}:{line_number}: invalid JSON ({exc.msg})") from exc
        if not payloads:
            raise InputError(f"{path}: no requests found")
        return payloads

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputError(
            f"{path}: invalid JSON ({exc.msg} at line {exc.lineno})"
        ) from exc

    if isinstance(data, list):
        return [(item, f"{path}[{position}]") for position, item in enumerate(data)]
    if isinstance(data, dict):
        for key in ("requests", "turns", "samples"):
            value = data.get(key)
            if isinstance(value, list):
                return [(item, f"{path}.{key}[{position}]") for position, item in enumerate(value)]
        return [(data, path)]
    raise InputError(f"{path}: expected a request object, an array of requests, or JSONL")


def load_turns(
    path: str,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> List[Turn]:
    """Load and normalize every request in ``path``."""
    payloads = load_payloads(path)
    return [
        parse_turn(payload, index, source, provider=provider, model=model)
        for index, (payload, source) in enumerate(payloads)
    ]
