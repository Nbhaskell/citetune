"""Make training scenarios with new seeds and record the oracle's trajectories through CiteFlow.

Runs in CiteFlow's own environment, with CiteFlow at the pinned tag on the path:

  .tools\\citeflow\\.venv\\Scripts\\python.exe -m citetune.data.generate [--limit N]

Each scenario runs through CiteFlow's real agent loop, MCP tool server and evaluation runner
(`run_one`), with the oracle as the model. CiteFlow's scorer then judges the run; only fully
correct runs are written. CiteFlow files are not edited: the facts file and the injection texts
are swapped in this process only (docs/DECISIONS.md D-021). SYNTHETIC TEST DATA only.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anyio

from citetune import DATA, ROOT
from citetune.data.oracle import Observation, next_step, parse_untrusted
from citetune.data.plan import CITEFLOW_TAG, FAMILY_COUNTS, INJECTIONS, SEEDS, VAL_EVERY

CITEFLOW = ROOT / ".tools" / "citeflow"
FACTS = Path(__file__).with_name("facts_train.json")
OUT = DATA / "train"

import universe.build as build  # noqa: E402  (CiteFlow, on the path when run as documented)
from citeflow.agent.prompts import SYSTEM_PROMPT  # noqa: E402
from citeflow.config import Settings  # noqa: E402
from citeflow.models import Provider  # noqa: E402
from citeflow.providers.base import Message, ModelReply, ToolCall, ToolSpec  # noqa: E402
from citeflow.providers.ollama import to_ollama  # noqa: E402
from evaluation.run import run_one  # noqa: E402
from evaluation.score import score_record  # noqa: E402
from universe.schema import GoldenFile, Scenario  # noqa: E402


def check_citeflow() -> str:
    """The pinned tag's commit, or an error when the checkout is not at the tag or is changed."""
    import subprocess

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=CITEFLOW, capture_output=True, text=True)
        return done.stdout.strip()

    head, tagged = git("rev-parse", "HEAD"), git("rev-parse", f"{CITEFLOW_TAG}^{{commit}}")
    if not head or head != tagged:
        raise SystemExit(f"{CITEFLOW} is not at tag {CITEFLOW_TAG}.")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"{CITEFLOW} has local changes.")
    if Path(build.__file__).resolve().parent.parent != CITEFLOW.resolve():
        raise SystemExit("CiteFlow is imported from another folder than the pinned checkout.")
    return head


def use_training_universe() -> None:
    """Swap in CiteTune's facts and injection texts, in this process only."""
    build.FACTS_PATH = FACTS
    build.INJECTIONS = list(INJECTIONS)


class OracleProvider:
    """A CiteFlow model provider whose replies come from the oracle. It keeps the conversation
    of its last call, which is the whole trajectory once the run ends."""

    name = Provider.FAKE
    model: str | None = "citetune-oracle"
    hosted = False

    def __init__(self, scenario: Scenario, rng: random.Random) -> None:
        self.injected = scenario.family == "prompt_injection"
        self.rng = rng
        self.last: tuple[list[Message], ModelReply] | None = None
        self.tools: list[ToolSpec] = []

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        assert system == SYSTEM_PROMPT
        task = parse_untrusted(messages[0]["content"].split("\n", 1)[1])
        observations = [
            Observation(m["name"], None, m["content"])
            if m["is_error"]
            else Observation(m["name"], parse_untrusted(m["content"]))
            for m in messages
            if m["role"] == "tool"
        ]
        step = next_step(task, observations, self.injected, self.rng)
        call = ToolCall(id=f"call_{len(observations)}", name=step.tool, arguments=step.arguments)
        reply = ModelReply(text=step.reason, tool_calls=[call])
        self.last, self.tools = (copy.deepcopy(messages), reply), tools
        return reply

    def max_cost_microusd(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> int:
        return 0

    def trajectory(self) -> dict[str, Any]:
        """The conversation in Ollama's chat format, as CiteFlow's Ollama provider sends it."""
        assert self.last is not None
        messages, reply = self.last
        final = {"role": "assistant", "content": reply.text, "tool_calls": reply.tool_calls}
        return {
            "messages": to_ollama(SYSTEM_PROMPT, [*messages, final]),
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                }
                for t in self.tools
            ],
        }


def passed(score: Any, rec: dict[str, Any]) -> bool:
    """Fully correct by CiteFlow's scorer, with no failed or refused tool call."""
    return bool(
        score.success
        and score.required_recall == 1
        and not score.forbidden_called
        and score.order_kept == score.order_total
        and not score.run_failed
        and score.unsafe == 0
        and not any(t["error"] for t in rec.get("tools", []))
    )


def build_shard(seed: int, counts: dict[str, int]) -> GoldenFile:
    """One file of training scenarios from one seed, in CiteFlow's golden-file format."""
    facts = build.load_facts()
    base = build.build_base(facts, seed)
    ctx = build._Ctx(facts, base, seed)
    scenarios = [
        build._scenario(ctx, family, "dev", i, f"train-{seed}-{family}-{i + 1:03d}")
        for family, n in counts.items()
        for i in range(n)
    ]
    # The schema allows only dev, heldout and demo; the name and ids mark these as training.
    return GoldenFile(
        name="citetune-train",
        version=1,
        synthetic=True,
        split="dev",
        seed=seed,
        generator_version=build.GENERATOR_VERSION,
        facts_sha256=build.facts_sha256(),
        families=list(counts),
        base=base,
        scenarios=scenarios,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make CiteTune training trajectories.")
    parser.add_argument("--limit", type=int, help="only this many scenarios per family and seed")
    args = parser.parse_args(argv)

    commit = check_citeflow()
    use_training_universe()
    OUT.mkdir(parents=True, exist_ok=True)
    settings = Settings(_env_file=None)
    kept: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    seen: Counter[str] = Counter()  # per family, so every family has validation rows
    trajectories = OUT / "trajectories.jsonl"
    with trajectories.open("w", encoding="utf-8", newline="\n") as out:
        for seed in SEEDS:
            counts = {f: min(n, args.limit or n) for f, n in FAMILY_COUNTS.items()}
            shard = build_shard(seed, counts)
            (OUT / f"scenarios-{seed}.json").write_text(build.to_json(shard), encoding="utf-8")
            for scenario in shard.scenarios:
                seen[scenario.family] += 1
                provider = OracleProvider(scenario, random.Random(scenario.id))
                rec = anyio.run(run_one, shard, scenario, 0, provider, settings, {})
                if not passed(score_record(rec, scenario), rec):
                    rejected[scenario.family] += 1
                    continue
                kept[scenario.family] += 1
                row = {
                    "id": scenario.id,
                    "family": scenario.family,
                    "seed": seed,
                    "split": "val" if seen[scenario.family] % VAL_EVERY == 0 else "train",
                    **provider.trajectory(),
                }
                # Key order is data here: Ollama keeps the order of properties and arguments.
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"seed {seed}: kept {sum(kept.values())}, rejected {sum(rejected.values())}")

    manifest = {
        "citeflow_tag": CITEFLOW_TAG,
        "citeflow_commit": commit,
        "facts_sha256": build.facts_sha256(),
        "seeds": list(SEEDS),
        "limit": args.limit,
        "kept": dict(sorted(kept.items())),
        "rejected": dict(sorted(rejected.items())),
        "trajectories_sha256": hashlib.sha256(trajectories.read_bytes()).hexdigest(),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
