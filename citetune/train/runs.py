"""Phase 3 training runs, one config file each (configs/<id>.json).

  python -m citetune.train.runs train configs/ID.json [--max-steps N] [--force] [--resume]
  python -m citetune.train.runs export configs/ID.json   merge into 16-bit, GGUF, Ollama
  python -m citetune.train.runs dev configs/ID.json      CiteFlow dev run, 3 passes

Training refuses to start while Ollama has a model loaded (TRD section 6: no GPU training while
CiteFlow's local checks run), unless --force. A full run writes reports/runs/<id>.json with the
base revision, data hash, settings, library versions, seed, duration and loss curves.
--max-steps is a trial: it writes nothing to reports/. A full run saves a checkpoint every
`save_steps` optimizer steps; --resume continues from the last one, and a run without it starts
from zero and deletes old checkpoints.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from citetune import DATA, ROOT
from citetune.train.render import samples

TRAIN = DATA / "train"
OLLAMA_URL = os.environ.get("CITETUNE_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
SIZES = ("1.7b", "4b")


@dataclass(frozen=True)
class RunConfig:
    id: str
    size: str
    fraction: float = 1.0
    reasons: bool = True
    epochs: float = 1.0
    learning_rate: float = 2e-4
    lora_r: int = 16
    lora_alpha: int = 32
    grad_accum: int = 16
    max_length: int = 4096
    qlora: bool = False
    eval_samples: int = 200
    eval_steps: int = 100
    seed: int = 0
    save_steps: int = 40  # about 10 min for 1.7B and 20 min for 4B
    flag_repeat: int = 1  # each flag_for_person sample appears this many times in training


def load_config(path: Path) -> RunConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(data) - {f.name for f in fields(RunConfig)}
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    config = RunConfig(**data)
    if config.id != path.stem:
        raise ValueError("The id must equal the file name.")
    if config.size not in SIZES:
        raise ValueError(f"size must be one of {SIZES}")
    if not 0 < config.fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    return config


def build_rows(
    trajectories: Sequence[dict[str, Any]],
    split: str,
    fraction: float,
    reasons: bool,
    flag_repeat: int = 1,
) -> list[dict[str, str]]:
    """Prompt-completion samples. A fraction keeps the first part of each family, so every
    family stays in. Without reasons the assistant text is empty, which also changes the history:
    Ollama then shows each earlier tool call instead of the text. `flag_repeat` repeats each
    stop decision (a flag_for_person reply): it is one token among about 45 easy ones, so in the
    mean loss it barely counts and one epoch does not learn it."""
    chosen = [t for t in trajectories if t["split"] == split]
    per_family = Counter(t["family"] for t in chosen)
    keep = {f: max(1, round(n * fraction)) for f, n in per_family.items()}
    seen: Counter[str] = Counter()
    rows: list[dict[str, str]] = []
    for t in chosen:
        seen[t["family"]] += 1
        if seen[t["family"]] > keep[t["family"]]:
            continue
        if not reasons:
            t = copy.deepcopy(t)
            for m in t["messages"]:
                if m["role"] == "assistant":
                    m["content"] = ""
        for s in samples(t):
            repeat = flag_repeat if '"name": "flag_for_person"' in s["completion"] else 1
            rows.extend([s] * repeat)
    return rows


def _fetch_json(url: str) -> Mapping[str, object]:
    with urllib.request.urlopen(url, timeout=5) as response:
        data: Mapping[str, object] = json.load(response)
    return data


def loaded_models(
    url: str, fetch: Callable[[str], Mapping[str, object]] = _fetch_json
) -> list[str]:
    models = fetch(f"{url}/api/ps").get("models") or []
    assert isinstance(models, list)
    return [str(m["name"]) for m in models]


def _versions() -> dict[str, str]:
    from importlib.metadata import version

    names = ("torch", "transformers", "peft", "trl", "bitsandbytes", "datasets", "accelerate")
    return {n: version(n) for n in names}


def run_train(config: RunConfig, max_steps: int | None, resume: bool = False) -> Path:
    from citetune.baseline import BASES
    from citetune.train.sft import TrainSettings, train

    base, revision = BASES[config.size]
    manifest = json.loads((TRAIN / "manifest.json").read_text(encoding="utf-8"))
    with (TRAIN / "trajectories.jsonl").open(encoding="utf-8") as f:
        trajectories = [json.loads(line) for line in f]
    rows = build_rows(trajectories, "train", config.fraction, config.reasons, config.flag_repeat)
    eval_rows = build_rows(trajectories, "val", 1.0, config.reasons)[: config.eval_samples]
    out = DATA / "runs" / config.id
    settings = TrainSettings(
        base_model=base,
        revision=revision,
        data=TRAIN / "trajectories.jsonl",
        out_dir=out,
        max_steps=max_steps or -1,
        epochs=None if max_steps else config.epochs,
        learning_rate=config.learning_rate,
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        max_length=config.max_length,
        grad_accum=config.grad_accum,
        qlora=config.qlora,
        eval_steps=0 if max_steps else config.eval_steps,
        logging_steps=1 if max_steps else 10,
        seed=config.seed,
        save_steps=0 if max_steps else config.save_steps,
    )
    if not resume:
        shutil.rmtree(out / "checkpoints", ignore_errors=True)
    started = time.time()
    adapter = train(settings, rows, eval_rows, resume)
    seconds = round(time.time() - started)
    print(f"{len(rows)} samples, {seconds} s")
    if max_steps:
        return adapter
    log = json.loads((out / "run.json").read_text(encoding="utf-8"))
    record = {
        "id": config.id,
        "config": asdict(config),
        "base_model": base,
        "revision": revision,
        "data": {
            "trajectories_sha256": manifest["trajectories_sha256"],
            "citeflow_commit": manifest["citeflow_commit"],
            "train_samples": len(rows),
            "eval_samples": len(eval_rows),
        },
        "versions": _versions(),
        "seconds": seconds,  # of the last start only when the run was resumed
        "resumed": resume,
        "steps": log["steps"],
        "loss": log["loss"],
        "eval_loss": log["eval_loss"],
    }
    path = ROOT / "reports" / "runs" / f"{config.id}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Run record: {path.relative_to(ROOT)}")
    return adapter


def run_export(config: RunConfig) -> str:
    from citetune.baseline import BASES
    from citetune.export.gguf import export, merge

    base, revision = BASES[config.size]
    out = DATA / "runs" / config.id
    merged = merge(base, revision, out / "adapter", out / "merged")
    name = f"citetune-{config.id}:{config.size}"
    export(merged, out, name)
    shutil.rmtree(merged)  # the GGUF is kept; the 16-bit copy is large (RAID R-11)
    return name


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m citetune.train.runs")
    parser.add_argument("step", choices=["train", "export", "dev"])
    parser.add_argument("config", type=Path)
    parser.add_argument("--max-steps", type=int, help="a short trial; writes nothing to reports/")
    parser.add_argument("--force", action="store_true", help="train even if Ollama has a model")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.step == "train":
        busy = [] if args.force else loaded_models(OLLAMA_URL)
        if busy:
            raise SystemExit(f"Ollama has models loaded ({', '.join(busy)}); stop them first.")
        run_train(config, args.max_steps, args.resume)
    elif args.step == "export":
        print(run_export(config))
    else:
        from citetune.baseline import run_dev

        run_dev(f"citetune-{config.id}:{config.size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
