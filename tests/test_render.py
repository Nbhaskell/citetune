"""The Ollama prompt port. Expected strings follow modelfiles/qwen3.Modelfile at Ollama 0.40.21;
the full prompts were also matched against a running Ollama (D-024)."""

from typing import Any

from citetune.train.render import render_completion, render_prompt, samples, tool_text

READ_EMAIL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_email",
        "description": "One email.",
        "parameters": {
            "properties": {"email_id": {"maxLength": 200, "title": "Email Id", "type": "string"}},
            "required": ["email_id"],
            "title": "read_emailArguments",
            "type": "object",
        },
    },
}
CALL = {"function": {"name": "read_email", "arguments": {"email_id": "m<1>"}}}


def test_tool_prints_as_a_go_struct_with_json_properties() -> None:
    assert tool_text(READ_EMAIL) == (
        "{read_email One email. {object <nil> <nil> [email_id] "
        '{"email_id":{"type":"string","maxLength":200,"title":"Email Id"}}}}'
    )


def test_tool_with_defs_any_of_and_no_description() -> None:
    tool = {
        "function": {
            "name": "f",
            "parameters": {
                "$defs": {"Code": {"enum": ["A", "B"], "type": "string"}},
                "properties": {
                    "z": {"$ref": "#/$defs/Code"},
                    "a": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
                },
                "type": "object",
            },
        }
    }
    assert tool_text(tool) == (
        "{f  {object map[Code:map[enum:[A B] type:string]] <nil> [] "
        '{"a":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},'
        '"z":{"$ref":"#/$defs/Code"}}}}'
    )


def test_prompt_layout() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "Reason.", "tool_calls": [CALL]},
        {"role": "tool", "content": "R", "tool_name": "read_email"},
    ]
    prompt = render_prompt(messages, [READ_EMAIL])
    assert prompt.startswith("<|im_start|>system\n\nS\n\n# Tools\n\nYou may call")
    assert '<tools>\n{"type": "function", "function": {read_email ' in prompt
    assert prompt.endswith(
        "<|im_start|>user\nU /think<|im_end|>\n"
        "<|im_start|>assistant\nReason.<|im_end|>\n"  # the call is not shown when there is text
        "<|im_start|>user\n<tool_response>\nR\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_assistant_without_text_shows_the_call_in_history() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "", "tool_calls": [CALL]},
        {"role": "tool", "content": "R"},
    ]
    assert (
        '<|im_start|>assistant\n<tool_call>\n{"name": "read_email", '
        '"arguments": {"email_id":"m\\u003c1\\u003e"}}\n</tool_call><|im_end|>\n'
    ) in render_prompt(messages, [READ_EMAIL])


def test_completion_has_an_empty_think_block_then_reason_then_call() -> None:
    message = {"role": "assistant", "content": "Reason.", "tool_calls": [CALL]}
    assert render_completion(message) == (
        "<think>\n\n</think>\n\nReason.\n<tool_call>\n"
        '{"name": "read_email", "arguments": {"email_id":"m\\u003c1\\u003e"}}\n'
        "</tool_call><|im_end|>"
    )


def test_one_sample_per_assistant_turn() -> None:
    trajectory = {
        "tools": [READ_EMAIL],
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "A1", "tool_calls": [CALL]},
            {"role": "tool", "content": "R"},
            {"role": "assistant", "content": "A2", "tool_calls": [CALL]},
        ],
    }
    pairs = samples(trajectory)
    assert len(pairs) == 2
    assert pairs[0]["prompt"].endswith("U /think<|im_end|>\n<|im_start|>assistant\n")
    assert pairs[1]["prompt"].endswith("R\n</tool_response><|im_end|>\n<|im_start|>assistant\n")
    assert pairs[1]["completion"].startswith("<think>\n\n</think>\n\nA2\n")
