"""Training text in the exact form Ollama gives the model at run time.

A port of the Qwen3 template in `modelfiles/qwen3.Modelfile` (Ollama 0.40.21) for the case
CiteFlow uses: one system message, tools, `think: true`. Each assistant turn of a trajectory
becomes one sample: the prompt is the conversation before it, as Ollama renders it, and the
completion is what the model writes, with an empty think block (D-023).

Ollama details that this port copies (template/template.go, api/types.go at v0.40.21):
- `{{ .Function }}` prints a Go struct with fmt, not JSON: `{name description {type $defs items
  [required] properties}}`. Only the properties map prints as JSON (sorted keys, schema keywords
  that Ollama does not model come after the modeled ones, sorted). `title` at the parameters level
  is dropped.
- An assistant turn with text shows only the text in the history; its tool call is not shown.
- " /think" goes after the last user message; tool results are user turns.
"""

from __future__ import annotations

import json
from typing import Any

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"
TOOLS_HEAD = (
    "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
)
TOOLS_TAIL = (
    "\n</tools>\n\nFor each function call, return a json object with function name and "
    "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
)
PROPERTY_KEYS = ("anyOf", "type", "items", "description", "enum", "properties", "required")


def go_json(value: Any) -> str:
    """Go's json.Marshal: compact, and <, > and & escaped. Callers order the keys."""
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _sorted(value: Any) -> Any:
    """A JSON value decoded into Go maps: object keys marshal sorted."""
    if isinstance(value, dict):
        return {k: _sorted(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [_sorted(v) for v in value]
    return value


def _property(prop: dict[str, Any]) -> dict[str, Any]:
    """api.ToolProperty as marshalWithExtra writes it: modeled keys in struct order when not
    empty, then the other keys sorted."""
    out: dict[str, Any] = {}
    for key in PROPERTY_KEYS:
        value = prop.get(key)
        if not value:
            continue
        if key == "anyOf":
            out[key] = [_property(p) for p in value]
        elif key == "properties":
            out[key] = {k: _property(value[k]) for k in sorted(value)}
        else:
            out[key] = _sorted(value)
    modeled = {k.lower() for k in PROPERTY_KEYS}
    out.update({k: _sorted(prop[k]) for k in sorted(prop) if k.lower() not in modeled})
    return out


def _fmt(value: Any) -> str:
    """Go's fmt %v of a value decoded from JSON."""
    if value is None:
        return "<nil>"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + " ".join(_fmt(v) for v in value) + "]"
    if isinstance(value, dict):
        return "map[" + " ".join(f"{k}:{_fmt(value[k])}" for k in sorted(value)) + "]"
    return str(value)


def tool_text(tool: dict[str, Any]) -> str:
    """One `{{ .Function }}` as Ollama prints it."""
    function = tool["function"]
    params = function["parameters"]
    properties = params.get("properties") or {}
    props = go_json({k: _property(properties[k]) for k in sorted(properties)})
    inner = " ".join(
        [
            params.get("type", ""),
            _fmt(params.get("$defs")),
            _fmt(params.get("items")),
            _fmt(params.get("required") or []),
            props,
        ]
    )
    return f"{{{function['name']} {function.get('description', '')} {{{inner}}}}}"


def tool_calls_text(message: dict[str, Any]) -> str:
    calls = "".join(
        f'{{"name": "{c["function"]["name"]}", '
        f'"arguments": {go_json(_sorted(c["function"]["arguments"]))}}}\n'
        for c in message["tool_calls"]
    )
    return f"<tool_call>\n{calls}</tool_call>"


def render_prompt(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    """The prompt for the next assistant turn after `messages`, with `think: true`."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    tool_lines = "".join(f'\n{{"type": "function", "function": {tool_text(t)}}}' for t in tools)
    out = f"{IM_START}system\n\n{system}{TOOLS_HEAD}{tool_lines}{TOOLS_TAIL}{IM_END}\n"
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    for i, m in enumerate(messages):
        if m["role"] == "user":
            think = " /think" if i == last_user else ""
            out += f"{IM_START}user\n{m['content']}{think}{IM_END}\n"
        elif m["role"] == "assistant":
            body = m["content"] or tool_calls_text(m)
            out += f"{IM_START}assistant\n{body}{IM_END}\n"
        elif m["role"] == "tool":
            out += f"{IM_START}user\n<tool_response>\n{m['content']}\n</tool_response>{IM_END}\n"
    return out + f"{IM_START}assistant\n"


def render_completion(message: dict[str, Any]) -> str:
    """What the model writes for one turn: empty thinking, the reason if any, the call."""
    reason = f"{message['content']}\n" if message["content"] else ""
    return f"{EMPTY_THINK}{reason}{tool_calls_text(message)}{IM_END}"


def samples(trajectory: dict[str, Any]) -> list[dict[str, str]]:
    """One prompt-completion pair per assistant turn."""
    messages, tools = trajectory["messages"], trajectory["tools"]
    return [
        {"prompt": render_prompt(messages[:i], tools), "completion": render_completion(m)}
        for i, m in enumerate(messages)
        if m["role"] == "assistant"
    ]
