"""Phase 2 baseline plumbing. Nothing here starts Ollama, CiteFlow or a download."""

from pathlib import Path

import pytest

from citetune.baseline import (
    BASES,
    CITEFLOW_RUNS,
    collect_run_file,
    ollama_name,
    run_command,
    score_command,
)


def test_bases_are_the_pinned_qwen3_models() -> None:
    assert BASES["1.7b"] == ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    assert BASES["4b"] == ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c")
    assert ollama_name("4b") == "citetune-base:4b"


def test_run_command_uses_the_unchanged_citeflow_runner() -> None:
    args, env = run_command("citetune-base:1.7b", {"PATH": "p", "CITEFLOW_PROVIDER": "anthropic"})
    assert args[1:] == ["-m", "evaluation.run", "--split", "dev", "--repeats", "3"]
    assert args[0].endswith("python.exe") or args[0].endswith("python")
    assert env["CITEFLOW_PROVIDER"] == "ollama"
    assert env["CITEFLOW_OLLAMA_MODEL"] == "citetune-base:1.7b"
    assert env["PATH"] == "p"


def test_new_run_file_is_moved_out_of_the_checkout(tmp_path: Path) -> None:
    runs, dest = tmp_path / "runs", tmp_path / "reports"
    runs.mkdir()
    (runs / "dev-old.jsonl").write_text("old", encoding="utf-8")
    before = set(runs.iterdir())
    (runs / "dev-ollama-citetune-base-1.7b-1.jsonl").write_text("new", encoding="utf-8")
    moved = collect_run_file(runs, before, dest)
    assert moved == dest / "dev-ollama-citetune-base-1.7b-1.jsonl"
    assert moved.read_text(encoding="utf-8") == "new"
    assert sorted(p.name for p in runs.iterdir()) == ["dev-old.jsonl"]


def test_no_new_or_several_new_run_files_is_an_error(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    with pytest.raises(SystemExit, match="1 new run file"):
        collect_run_file(runs, set(), tmp_path / "reports")
    (runs / "a.jsonl").write_text("", encoding="utf-8")
    (runs / "b.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="1 new run file"):
        collect_run_file(runs, set(), tmp_path / "reports")


def test_score_command_reads_given_files_with_absolute_paths(tmp_path: Path) -> None:
    files = [tmp_path / "a.jsonl", CITEFLOW_RUNS / "dev-ollama-qwen3-8b-x.jsonl"]
    args = score_command(files)
    assert args[1:3] == ["-m", "evaluation.score"]
    assert args[3:] == [str(f.resolve()) for f in files]
