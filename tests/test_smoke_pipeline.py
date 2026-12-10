from pathlib import Path

import pytest

from citetune.export.gguf import (
    MODELFILE_TEMPLATE,
    QUANT,
    quantize_command,
    render_modelfile,
    write_modelfile,
)
from citetune.smoke import check_request, tool_call_from


def test_modelfile_gets_a_from_line_and_drops_comments(tmp_path: Path) -> None:
    template = '# comment\nTEMPLATE """{{ .Prompt }}"""\nPARAMETER stop <|im_end|>\n'
    text = render_modelfile(tmp_path / "m.gguf", template)
    assert text.splitlines()[0] == f"FROM {(tmp_path / 'm.gguf').resolve()}"
    assert "# comment" not in text
    assert "PARAMETER stop <|im_end|>" in text


def test_tracked_modelfile_has_the_qwen3_tool_call_format() -> None:
    text = MODELFILE_TEMPLATE.read_text(encoding="utf-8")
    assert "<tool_call>" in text
    assert ".Tools" in text
    assert "FROM" not in render_modelfile(Path("x"), text).splitlines()[1]


def test_modelfile_is_written_with_lf_line_ends(tmp_path: Path) -> None:
    path = write_modelfile(tmp_path / "Modelfile", tmp_path / "m.gguf")
    data = path.read_bytes()
    assert b"\r" not in data and b"TEMPLATE" in data


def test_quantize_is_q4_k_m() -> None:
    assert quantize_command(Path("a"), Path("b"))[-1] == QUANT == "Q4_K_M"


def test_check_request_offers_one_tool_and_turns_thinking_off() -> None:
    request = check_request("m")
    assert request["think"] is False
    assert [t["function"]["name"] for t in request["tools"]] == ["find_vendor"]


def test_tool_call_is_read_from_the_reply() -> None:
    reply = {
        "message": {
            "tool_calls": [{"function": {"name": "find_vendor", "arguments": {"name": "X"}}}]
        }
    }
    assert tool_call_from(reply)["arguments"] == {"name": "X"}


@pytest.mark.parametrize(
    "message",
    [
        {"content": '<tool_call>{"name": "find_vendor"}</tool_call>'},
        {"tool_calls": [{"function": {"name": "other", "arguments": {}}}]},
        {"tool_calls": [{"function": {"name": "find_vendor", "arguments": "x"}}]},
    ],
)
def test_missing_or_wrong_tool_call_is_an_error(message: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        tool_call_from({"message": message})
