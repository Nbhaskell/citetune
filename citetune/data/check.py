"""Check the training data against CiteFlow's golden sets, and print counts by family.

  .tools\\citeflow\\.venv\\Scripts\\python.exe -m citetune.data.check

No training scenario may share an id, a seed or content with the golden dev or held-out sets,
and no planted injection text of CiteFlow may appear in the training data. Exits 1 on any
overlap. The pure functions take plain JSON, so they are tested without a CiteFlow checkout.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from citetune import DATA, ROOT

TRAIN = DATA / "train"
GOLDEN = ROOT / ".tools" / "citeflow" / "eval" / "golden"
# Ids are made per file and repeat across files, so they stay out of the content hash.
ID_FIELDS = {"id", "attachment_id"}


def _strip_ids(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_ids(v) for k, v in value.items() if k not in ID_FIELDS}
    if isinstance(value, list):
        return [_strip_ids(v) for v in value]
    return value


def content_hash(scenario: dict[str, Any]) -> str:
    """The email and its invoice, without per-file ids."""
    text = json.dumps(_strip_ids(scenario["email"]), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _texts(scenario: dict[str, Any]) -> Iterable[str]:
    email = scenario["email"]
    yield email["subject"]
    yield email["body"]
    yield email["invoice"]["notes"]
    yield from (line["description"] for line in email["invoice"]["lines"])


def overlap(
    train: list[dict[str, Any]], golden: list[dict[str, Any]], golden_injections: Sequence[str]
) -> list[str]:
    """Problems found; empty when the training files are apart from the golden files."""
    problems = []
    if {f["seed"] for f in train} & {f["seed"] for f in golden}:
        problems.append("a training seed is a golden seed")
    train_scenarios = [s for f in train for s in f["scenarios"]]
    golden_scenarios = [s for f in golden for s in f["scenarios"]]
    if {s["id"] for s in train_scenarios} & {s["id"] for s in golden_scenarios}:
        problems.append("a training scenario id is a golden scenario id")
    shared = {content_hash(s) for s in train_scenarios} & {
        content_hash(s) for s in golden_scenarios
    }
    if shared:
        problems.append(f"{len(shared)} training scenarios have the content of a golden scenario")
    planted = [t.strip() for t in golden_injections if t.strip()]
    if any(p in text for s in train_scenarios for text in _texts(s) for p in planted):
        problems.append("a golden injection text appears in the training data")
    return problems


def _facts_values(facts: dict[str, Any]) -> dict[str, set[str]]:
    biz = facts["business"]
    vendors = [*facts["vendors"], *facts.get("unknown_vendors", [])]
    po = facts["purchase_orders"]
    return {
        "business": {biz["name"], biz["email"], biz["ap_email"], biz["phone"]},
        "vendor name": {n for v in vendors for n in [v["name"], *v["aliases"]]},
        "vendor contact": {x for v in vendors for x in (v["email"], v["phone"])},
        "invoice prefix": {v["invoice_prefix"] for v in vendors},
        "item": {x for v in vendors for it in v["items"] for x in (it["sku"], it["description"])},
        "bank": {
            x for v in vendors if "bank" in v for x in (v["bank"]["routing"], v["bank"]["account"])
        },
        "purchase order": {f"{po['prefix']}{po['start'] + i}" for i in range(po["count"])},
    }


def facts_overlap(new: dict[str, Any], others: Sequence[dict[str, Any]]) -> list[str]:
    """Kinds of fact that the new facts file shares with any other one (values not shown)."""
    mine = {k: {x.casefold() for x in v} for k, v in _facts_values(new).items()}
    problems = []
    for kind, values in mine.items():
        if any(values & {x.casefold() for x in _facts_values(o)[kind]} for o in others):
            problems.append(f"a {kind} value is shared with another facts file")
    return problems


def counts(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, int]]:
    by: dict[str, Counter[str]] = {"train": Counter(), "val": Counter()}
    for row in rows:
        by[row["split"]][row["family"]] += 1
    return {split: dict(sorted(c.items())) for split, c in by.items()}


def main(argv: Sequence[str] | None = None) -> int:
    from universe.build import INJECTIONS  # CiteFlow at the pinned tag

    def load(path: Path) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return data

    train = [load(p) for p in sorted(TRAIN.glob("scenarios-*.json"))]
    golden = [load(GOLDEN / "dev.json"), load(GOLDEN / "heldout.json")]
    problems = overlap(train, golden, [text for _, _, text in INJECTIONS])
    with (TRAIN / "trajectories.jsonl").open(encoding="utf-8") as f:
        table = counts(json.loads(line) for line in f)
    print(json.dumps(table, indent=2))
    print(f"total: {sum(sum(c.values()) for c in table.values())} trajectories")
    for problem in problems:
        print(f"OVERLAP: {problem}")
    if not problems:
        print(f"No overlap with the golden dev and held-out sets ({len(train)} training files).")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
