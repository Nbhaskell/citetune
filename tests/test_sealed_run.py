from pathlib import Path

import pytest

from citetune.sealed_run import compare, earlier_run


def head(model: str, sha: str = "abc") -> dict[str, object]:
    return {"kind": "header", "model": model, "golden": {"sha256": sha}}


def test_earlier_run_none_for_a_new_model() -> None:
    files = [(Path("a.jsonl"), head("other:1b"), 100)]
    assert earlier_run(files, "m:4b", "abc", 100) is None


def test_earlier_run_resumes_a_partial_run() -> None:
    files = [(Path("a.jsonl"), head("m:4b"), 40)]
    assert earlier_run(files, "m:4b", "abc", 100) == Path("a.jsonl")


def test_earlier_run_refuses_a_second_full_run() -> None:
    files = [(Path("a.jsonl"), head("m:4b"), 100)]
    with pytest.raises(SystemExit, match="once"):
        earlier_run(files, "m:4b", "abc", 100)


def test_earlier_run_refuses_a_run_on_another_set() -> None:
    files = [(Path("a.jsonl"), head("m:4b", sha="old"), 10)]
    with pytest.raises(SystemExit, match="another version"):
        earlier_run(files, "m:4b", "abc", 100)


def rows(tools: list[str], extra: str = "") -> list[dict[str, object]]:
    h = {**head("m:4b"), "split": "dev", "started_at": "t1", "repeats": 1}
    rec: dict[str, object] = {"kind": "result", "scenario": "s1", "tools": tools, "wall_ms": 5}
    if extra:
        rec[extra] = 1
    return [h, rec]


def test_compare_accepts_the_same_shape() -> None:
    cli = rows(["read_email", "finish_task"])
    ours = rows(["read_email", "finish_task"])
    ours[0]["started_at"] = "t2"
    ours[1]["wall_ms"] = 9
    assert compare(cli, ours) == []


def test_compare_finds_header_record_and_tool_differences() -> None:
    cli = rows(["read_email", "finish_task"])
    ours = rows(["read_email"], extra="new_key")
    ours[0]["repeats"] = 3
    problems = compare(cli, ours)
    assert any("header" in p and "repeats" in p for p in problems)
    assert any("keys" in p for p in problems)
    assert any("tools" in p for p in problems)
