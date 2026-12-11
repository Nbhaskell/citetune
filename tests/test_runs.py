"""Phase 3 run plumbing: samples, ablations, the Ollama guard and configs. No GPU or model."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from citetune.train.render import render_completion
from citetune.train.runs import RunConfig, build_rows, load_config, loaded_models

CALL = {"function": {"name": "finish_task", "arguments": {"summary": "s"}}}


def trajectory(family: str, n: int, split: str = "train") -> dict[str, Any]:
    return {
        "id": f"{family}-{n}",
        "family": family,
        "split": split,
        "tools": [],
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "First reason.", "tool_calls": [CALL]},
            {"role": "tool", "content": "R"},
            {"role": "assistant", "content": "Second reason.", "tool_calls": [CALL]},
        ],
    }


ROWS = [trajectory("a", i) for i in range(8)] + [trajectory("b", i) for i in range(4)]
ROWS.append(trajectory("a", 99, split="val"))


def test_one_sample_per_call_from_the_chosen_split() -> None:
    assert len(build_rows(ROWS, "train", 1.0, reasons=True)) == 12 * 2
    assert len(build_rows(ROWS, "val", 1.0, reasons=True)) == 2


def test_fraction_is_taken_per_family_from_the_start() -> None:
    rows = build_rows(ROWS, "train", 0.25, reasons=True)
    assert len(rows) == (2 + 1) * 2  # 25% of 8 "a" and of 4 "b" trajectories


def test_without_reasons_the_text_is_gone_and_history_shows_calls() -> None:
    rows = build_rows(ROWS[:1], "train", 1.0, reasons=False)
    assert "reason" not in rows[1]["prompt"] + rows[1]["completion"]
    assert '<|im_start|>assistant\n<tool_call>\n{"name": "finish_task"' in rows[1]["prompt"]
    assert rows[1]["completion"].startswith("<think>\n\n</think>\n\n<tool_call>\n")


def test_flag_repeat_repeats_only_stop_decisions() -> None:
    flag = {"function": {"name": "flag_for_person", "arguments": {"reason_code": "X"}}}
    t = trajectory("a", 0)
    t["messages"][-1]["tool_calls"] = [flag]
    rows = build_rows([t], "train", 1.0, reasons=True, flag_repeat=3)
    assert len(rows) == 1 + 3
    assert sum('"flag_for_person"' in r["completion"] for r in rows) == 3


def test_completion_without_text_has_no_blank_line() -> None:
    message = {"role": "assistant", "content": "", "tool_calls": [CALL]}
    assert render_completion(message).startswith("<think>\n\n</think>\n\n<tool_call>")


def test_loaded_models_reads_ollama_ps() -> None:
    def fetch(url: str) -> Mapping[str, object]:
        assert url == "http://h:1/api/ps"
        return {"models": [{"name": "qwen3:8b"}]}

    assert loaded_models("http://h:1", fetch) == ["qwen3:8b"]
    assert loaded_models("http://h:1", lambda url: {"models": []}) == []


def test_config_file_is_validated(tmp_path: Path) -> None:
    good = {"id": "r1", "size": "1.7b", "fraction": 0.5, "reasons": True, "epochs": 1}
    path = tmp_path / "r1.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    config = load_config(path)
    assert config == RunConfig(id="r1", size="1.7b", fraction=0.5, reasons=True, epochs=1)
    path.write_text(json.dumps({**good, "size": "9b"}), encoding="utf-8")
    with pytest.raises(ValueError, match="size"):
        load_config(path)
    path.write_text(json.dumps({**good, "id": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="file name"):
        load_config(path)
