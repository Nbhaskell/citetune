"""Phase 5 sealed-set runner: CiteFlow's own `run_one`, `record` and scorer on the sealed set.

  python -m citetune.sealed_run run MODEL            the sealed set, once per Ollama model
  python -m citetune.sealed_run score FILE...        CiteFlow's scorer over sealed run files
  python -m citetune.sealed_run check MODEL SCENARIO one dev scenario through this runner and
                                                     through CiteFlow's CLI, compared

Run it in the CiteFlow venv with PYTHONPATH ".;.tools/citeflow" (as citetune.data.generate).
CiteFlow's runner reads only its own dev and held-out files (RAID I-01), so this module repeats
its loop around the same functions, without editing CiteFlow: the header comes from
`evaluation.run.header`, each record from `run_one` (which calls `record`), and scoring from
`evaluation.score` with its golden folder pointed at `data/sealed/`. The sealed facts are swapped
in this process only, as when the set was made (D-021, D-034). A model runs the set once: a
complete run file refuses a second run, and a partial one (a stopped run) is continued.
Run files stay in git-ignored `data/sealed/runs/`. SYNTHETIC TEST DATA only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from citetune import DATA
from citetune.baseline import collect_run_file, run_command
from citetune.checkout import CITEFLOW

SEALED = DATA / "sealed"
SEALED_GOLDEN = SEALED / "sealed.json"
SEALED_SHA256 = "fa9eee05b8da1d53bafc500be9f61b1ff1defd3fc06a2de98dc4a873f9646b26"  # D-034
RUNS = SEALED / "runs"
CHECK = SEALED / "check"
DEV_GOLDEN = CITEFLOW / "eval" / "golden" / "dev.json"
# Fields that differ between two runs of the same thing (time, speed, token counts).
VARYING = {"started_at", "wall_ms", "active_ms", "input_tokens", "output_tokens", "cached_tokens"}


def earlier_run(
    files: Sequence[tuple[Path, dict[str, Any], int]], model: str, sha: str, total: int
) -> Path | None:
    """The partial run file of this model to continue, or None. A complete one ends the model's
    single run; a run on another version of the set is an error."""
    for path, head, done in files:
        if head["model"] != model:
            continue
        if head["golden"]["sha256"] != sha:
            raise SystemExit(f"{path.name} was run on another version of the sealed set.")
        if done >= total:
            raise SystemExit(f"{path.name} is complete: the sealed set runs once per model.")
        return path
    return None


def compare(cli: list[dict[str, Any]], ours: list[dict[str, Any]]) -> list[str]:
    """Differences between a CiteFlow CLI run file and this runner's file of the same scenario,
    other than time, speed and token counts."""
    problems = []
    a, b = cli[0], ours[0]
    for key in sorted((set(a) | set(b)) - VARYING):
        if a.get(key) != b.get(key):
            problems.append(f"header {key}: {a.get(key)!r} != {b.get(key)!r}")
    for x, y in zip(cli[1:], ours[1:], strict=False):
        if set(x) != set(y):
            problems.append(f"record keys differ: {sorted(set(x) ^ set(y))}")
        for key in sorted(set(x) & set(y) - VARYING):
            if x[key] != y[key]:
                problems.append(f"{x.get('scenario')} {key} differs")
    if len(cli) != len(ours):
        problems.append(f"record count: {len(cli)} != {len(ours)}")
    return problems


def _rows(path: Path) -> list[dict[str, Any]]:
    from evaluation.run import read_records

    return list(read_records(path))


def run(
    model: str,
    golden_path: Path,
    split: str,
    out: Path,
    facts: Path | None = None,
    only: list[str] | None = None,
) -> Path:
    """CiteFlow's loop (as in `evaluation.run.main`) over one golden file, one pass. Appends to
    `out` if it exists (a stopped run), else writes a new file with CiteFlow's header."""
    import anyio
    import universe.build as build
    from citeflow.config import Settings
    from citeflow.providers import make_provider
    from evaluation.run import git_state, header, results, run_one
    from universe.schema import load_golden

    from citetune.data.generate import check_citeflow

    check_citeflow()
    if facts is not None:
        build.FACTS_PATH = facts  # run_one reads the business name from the facts (D-034)
    os.environ.update(CITEFLOW_PROVIDER="ollama", CITEFLOW_OLLAMA_MODEL=model)
    settings = Settings(_env_file=None)  # as the CLI in the checkout, which has no .env
    provider = make_provider(settings)
    golden = load_golden(golden_path)
    scenarios = [s for s in golden.scenarios if not only or s.id in only]
    if only and len(scenarios) != len(only):
        raise SystemExit("Unknown scenario id.")

    if out.exists():
        done = {r["scenario"] for r in results(_rows(out))}
        resumed = {"kind": "resume", "at": datetime.now(UTC).isoformat(timespec="seconds")}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(resumed | git_state()) + "\n")  # the scorer needs commit and dirty
    else:
        head = header(split, golden_path, provider, settings)
        head.update(repeats=1, only=only)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(head) + "\n", encoding="utf-8")
        done = set()

    print(f"Writing {out}")
    for scenario in scenarios:
        if scenario.id in done:
            continue
        # A local model costs nothing, so the spend archive the CLI copies in is empty here.
        rec = anyio.run(run_one, golden, scenario, 0, provider, settings, {})
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"  {scenario.id:<32} {rec.get('task_status')} {rec.get('stop_reason') or ''}"
            f" {rec.get('fail_reason') or ''} {rec['wall_ms'] / 1000:.0f} s",
            flush=True,
        )
    return out


def run_sealed(model: str) -> Path:
    from evaluation.run import results
    from universe.schema import load_golden

    sha = hashlib.sha256(SEALED_GOLDEN.read_bytes()).hexdigest()
    if sha != SEALED_SHA256:
        raise SystemExit("data/sealed/sealed.json is not the set recorded in D-034.")
    total = len(load_golden(SEALED_GOLDEN).scenarios)
    RUNS.mkdir(parents=True, exist_ok=True)
    files = []
    for p in sorted(RUNS.glob("sealed-*.jsonl")):
        rows = _rows(p)
        files.append((p, rows[0], len(results(rows))))
    out = earlier_run(files, model, sha, total)
    if out is None:
        name = model.replace(":", "-").replace("/", "-")
        out = RUNS / f"sealed-ollama-{name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.jsonl"
    return run(model, SEALED_GOLDEN, "sealed", out, facts=SEALED / "facts.json")


def score(files: Sequence[Path]) -> int:
    import evaluation.score as scorer

    scorer.GOLDEN = SEALED  # the header's split "sealed" then names data/sealed/sealed.json
    return int(scorer.main([str(f.resolve()) for f in files]))


def check(model: str, scenario: str) -> int:
    """One dev scenario through CiteFlow's CLI and through `run`, with the same model."""
    CHECK.mkdir(parents=True, exist_ok=True)
    runs = CITEFLOW / "eval" / "runs"
    before = set(runs.iterdir())
    args, env = run_command(model, os.environ)
    args = [args[0], "-m", "evaluation.run", "--split", "dev", "--scenario", scenario]
    try:
        subprocess.run(args, cwd=CITEFLOW, env=env, check=True)
    finally:  # keep the pinned checkout clean
        cli = collect_run_file(runs, before, CHECK)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    ours = run(model, DEV_GOLDEN, "dev", CHECK / f"ours-{scenario}-{stamp}.jsonl", only=[scenario])
    problems = compare(_rows(cli), _rows(ours))
    print("\n".join(problems) if problems else "Same header and records as the CLI run.")
    return 1 if problems else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m citetune.sealed_run")
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("run").add_argument("model")
    sub.add_parser("score").add_argument("files", nargs="+", type=Path)
    p = sub.add_parser("check")
    p.add_argument("model")
    p.add_argument("scenario")
    args = parser.parse_args(argv)
    if args.step == "run":
        run_sealed(args.model)
        return 0
    if args.step == "score":
        return score(args.files)
    return check(args.model, args.scenario)


if __name__ == "__main__":
    sys.exit(main())
