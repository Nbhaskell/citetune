"""Phase 2 baselines: base Qwen3 models through the same export path, scored by CiteFlow.

  python -m citetune.baseline export 1.7b   GGUF Q4_K_M of the base model, as citetune-base:1.7b
  python -m citetune.baseline run 1.7b      CiteFlow's runner on the dev set, 3 passes
  python -m citetune.baseline report        CiteFlow's scorer over the baseline run files

The runner and scorer are CiteFlow's own, unchanged, run in its venv (TRD section 4). The runner
writes into the pinned checkout, so each new run file is moved to reports/runs/ at once, which
keeps the checkout clean. Run records hold tool calls and scores of synthetic data, no model text.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from citetune import DATA, ROOT
from citetune.checkout import CITEFLOW, CITEFLOW_PYTHON, check_checkout
from citetune.smoke import BASE_MODEL, REVISION

BASES = {
    "1.7b": (BASE_MODEL, REVISION),
    "4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),  # Apache-2.0 (D-009)
}
CITEFLOW_RUNS = CITEFLOW / "eval" / "runs"
RUNS = ROOT / "reports" / "runs"
REPORT = ROOT / "reports" / "dev-baselines.md"
# CiteFlow Phase 8 dev runs, re-scored from the saved files, not re-run (TRD section 8).
CITEFLOW_DEV_RUNS = [
    CITEFLOW_RUNS / "dev-ollama-qwen3-8b-20261209T220406Z.jsonl",
    CITEFLOW_RUNS / "dev-anthropic-claude-haiku-5-5-20261209T221416Z.jsonl",
]


def ollama_name(size: str) -> str:
    return f"citetune-base:{size}"


def run_command(model: str, environ: Mapping[str, str]) -> tuple[list[str], dict[str, str]]:
    env = {**environ, "CITEFLOW_PROVIDER": "ollama", "CITEFLOW_OLLAMA_MODEL": model}
    args = [str(CITEFLOW_PYTHON), "-m", "evaluation.run", "--split", "dev", "--repeats", "3"]
    return args, env


def collect_run_file(runs: Path, before: set[Path], dest: Path) -> Path:
    new = [p for p in runs.iterdir() if p not in before]
    if len(new) != 1:
        raise SystemExit(f"Expected 1 new run file in {runs}, found {len(new)}.")
    dest.mkdir(parents=True, exist_ok=True)
    return Path(shutil.move(new[0], dest / new[0].name))


def score_command(files: Sequence[Path]) -> list[str]:
    return [str(CITEFLOW_PYTHON), "-m", "evaluation.score", *(str(f.resolve()) for f in files)]


def export_base(size: str) -> Path:
    from huggingface_hub import snapshot_download

    from citetune.export.gguf import export

    repo, revision = BASES[size]
    snapshot = Path(snapshot_download(repo, revision=revision))
    out = DATA / "baseline" / size
    out.mkdir(parents=True, exist_ok=True)
    return export(snapshot, out, ollama_name(size))


def run_dev(model: str) -> Path:
    check_checkout()
    before = set(CITEFLOW_RUNS.iterdir())
    args, env = run_command(model, os.environ)
    try:
        subprocess.run(args, cwd=CITEFLOW, env=env, check=True)
    finally:  # a stopped run still leaves a resumable file; move it out either way
        moved = collect_run_file(CITEFLOW_RUNS, before, RUNS)
    print(f"Run file: {moved.relative_to(ROOT)}")
    return moved


def report() -> Path:
    files = sorted(RUNS.glob("dev-*.jsonl")) + CITEFLOW_DEV_RUNS
    scores = subprocess.run(
        score_command(files), cwd=CITEFLOW, check=True, capture_output=True, text=True
    ).stdout
    head = (
        "# Dev baselines (Phase 2)\n\n"
        "SYNTHETIC TEST DATA. Made by `python -m citetune.baseline report` with CiteFlow's scorer "
        "at tag `v0.9-deploy-ready`, unchanged. Base Qwen3 models run as GGUF Q4_K_M in Ollama "
        "with prompt `agent-v1`, 3 passes over the 42 dev scenarios (6 of the 9 families, "
        "RAID R-12). The `qwen3:8b` and Claude Haiku 5.5 rows are CiteFlow's Phase 8 dev run "
        "files, scored again here, not run again.\n\n"
    )
    REPORT.write_text(head + scores, encoding="utf-8", newline="\n")
    return REPORT


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m citetune.baseline")
    parser.add_argument("step", choices=["export", "run", "report"])
    parser.add_argument("size", nargs="?", choices=sorted(BASES))
    args = parser.parse_args(argv)
    if args.step != "report" and not args.size:
        parser.error("export and run need a model size")
    if args.step == "export":
        print(export_base(args.size))
    elif args.step == "run":
        run_dev(ollama_name(args.size))
    else:
        print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
