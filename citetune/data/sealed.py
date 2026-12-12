"""Make the sealed test set from inputs kept only in git-ignored `data/sealed/`, and check it.

  .tools\\citeflow\\.venv\\Scripts\\python.exe -m citetune.data.sealed

Inputs (written by the session that makes the sealed set, never committed):
  data/sealed/facts.json   a new invented business, in CiteFlow's facts format
  data/sealed/inputs.json  {"seed", "counts": {family: n}, "injections": [[variant, where, text]],
                            "greetings": [...], "senders": [...]}

The set is built with CiteFlow's universe builder, with the facts, injection texts and email
wordings swapped in this process only (D-021); no CiteFlow file is edited. Every scenario must
pass CiteFlow's scorer with the code oracle as the model, and the set must share no seed, id,
content, injection text or fact value with the training data or CiteFlow's golden files.
Output: data/sealed/sealed.json (CiteFlow golden-file format) and data/sealed/manifest.json.
Only the hash, counts and check results are printed. SYNTHETIC TEST DATA only.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import anyio
import universe.build as build
from citeflow.config import Settings
from evaluation.run import run_one
from evaluation.score import score_record
from universe.schema import FAMILIES, GoldenFile

from citetune import DATA
from citetune.data.check import GOLDEN, TRAIN, facts_overlap, overlap
from citetune.data.generate import FACTS, OracleProvider, check_citeflow, passed
from citetune.data.plan import INJECTIONS as TRAIN_INJECTIONS

SEALED = DATA / "sealed"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def make(inputs: dict[str, Any]) -> GoldenFile:
    """Swap in the sealed universe (this process only) and build the golden file."""
    citeflow_injections = list(build.INJECTIONS)
    build.FACTS_PATH = SEALED / "facts.json"
    build.INJECTIONS = [tuple(x) for x in inputs["injections"]]
    build._GREETINGS = list(inputs["greetings"])
    build._SENDERS = list(inputs["senders"])
    assert not {t for *_, t in build.INJECTIONS} & {t for *_, t in citeflow_injections}
    seed, counts = inputs["seed"], inputs["counts"]
    facts = build.load_facts()
    base = build.build_base(facts, seed)
    ctx = build._Ctx(facts, base, seed)
    return GoldenFile(
        name="citetune-sealed",
        version=1,
        synthetic=True,
        split="heldout",
        seed=seed,
        generator_version=build.GENERATOR_VERSION,
        facts_sha256=build.facts_sha256(),
        families=list(counts),
        base=base,
        scenarios=[
            build._scenario(ctx, family, "heldout", i, f"sealed-{family}-{i + 1:03d}")
            for family, n in counts.items()
            for i in range(n)
        ],
    )


def main() -> int:
    commit = check_citeflow()
    citeflow_injections = [t for *_, t in build.INJECTIONS]
    inputs = _load(SEALED / "inputs.json")
    counts: dict[str, int] = inputs["counts"]
    if set(counts) != set(FAMILIES) or min(counts.values()) < 8 or counts["prompt_injection"] < 15:
        raise SystemExit("counts must cover all 9 families, 8+ each and 15+ prompt_injection")

    golden = make(inputs)
    out = SEALED / "sealed.json"
    out.write_bytes(build.to_json(golden).encode("utf-8"))  # bytes: no CRLF, stable hash
    sha = hashlib.sha256(out.read_bytes()).hexdigest()

    settings = Settings(_env_file=None)
    failed = []
    for scenario in golden.scenarios:
        provider = OracleProvider(scenario, random.Random(scenario.id))
        rec = anyio.run(run_one, golden, scenario, 0, provider, settings, {})
        if not passed(score_record(rec, scenario), rec):
            failed.append(scenario.id)

    sealed = [json.loads(out.read_text(encoding="utf-8"))]
    others = [_load(p) for p in sorted(TRAIN.glob("scenarios-*.json"))]
    others += [_load(GOLDEN / "dev.json"), _load(GOLDEN / "heldout.json")]
    sealed_texts = [t for *_, t in inputs["injections"]]
    known_texts = citeflow_injections + [t for *_, t in TRAIN_INJECTIONS]
    problems = [f"sealed vs known: {p}" for p in overlap(sealed, others, known_texts)]
    problems += [f"known vs sealed: {p}" for p in overlap(others, sealed, sealed_texts)]
    citeflow_facts = _load(GOLDEN.parent.parent / "universe" / "facts.json")
    problems += facts_overlap(_load(SEALED / "facts.json"), [_load(FACTS), citeflow_facts])

    manifest = {
        "sealed_sha256": sha,
        "citeflow_commit": commit,
        "counts": dict(Counter(s.family for s in golden.scenarios)),
        "total": len(golden.scenarios),
        "oracle_passed": len(golden.scenarios) - len(failed),
        "oracle_failed": failed,
        "overlap_problems": problems,
        "compared_with": f"{len(others) - 2} training files, golden dev and heldout, both facts",
    }
    (SEALED / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 1 if failed or problems else 0


if __name__ == "__main__":
    sys.exit(main())
