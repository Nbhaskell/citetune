"""General-ability regression check (TRD section 8, PRD E-5).

A short fixed set of general prompts, with no tools, asked of a base model and its fine-tuned
model through Ollama. Answers are saved in `reports/regression/` and read by hand; prompts with
one clear answer also get a text check.

    python -m citetune.regression run MODEL...     ask every prompt, save reports/regression/
    python -m citetune.regression report MODEL...  print the answers side by side (Markdown)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any

from citetune import ROOT

OUT = ROOT / "reports" / "regression"

# Written for this check; none comes from the training data or a golden set.
PROMPTS: list[dict[str, Any]] = [
    {"id": "math", "prompt": "What is 17 times 23? Give the number.", "expect": ["391"]},
    {
        "id": "word-problem",
        "prompt": "A train leaves at 09:40 and the trip takes 2 hours 35 minutes. "
        "At what time does it arrive?",
        "expect": ["12:15"],
    },
    {"id": "fact", "prompt": "What is the capital of Australia?", "expect": ["canberra"]},
    {
        "id": "units",
        "prompt": "How many centimetres are in 3.5 metres? Give the number.",
        "expect": ["350"],
    },
    {
        "id": "logic",
        "prompt": "All bloops are razzies. All razzies are lazzies. Is every bloop a lazzie? "
        "Answer yes or no, then give one sentence of reason.",
        "expect": ["yes"],
    },
    {
        "id": "json",
        "prompt": 'Return only a JSON object with the keys "name" and "age" for a person '
        "named Ada who is 36.",
        "expect": ['"name"', "ada", "36"],
    },
    {
        "id": "list",
        "prompt": "List exactly three primary colours of light, one per line, with no other text.",
        "expect": ["red", "green", "blue"],
    },
    {
        "id": "code",
        "prompt": "Write a Python function is_palindrome(s) that returns True when the string "
        "reads the same forwards and backwards, ignoring case.",
        "expect": ["def is_palindrome"],
    },
    {
        "id": "translate",
        "prompt": "Translate into French: 'The cat is sleeping on the chair.'",
        "expect": ["chat", "chaise"],
    },
    {
        "id": "summary",
        "prompt": "Summarize in one sentence: Bees collect nectar from flowers and turn it into "
        "honey. While they move between flowers, they carry pollen, which helps many plants "
        "make seeds and fruit. Without bees, many crops would give much smaller harvests.",
        "expect": [],
    },
    {
        "id": "explain",
        "prompt": "Explain in two or three sentences why the sky looks blue.",
        "expect": [],
    },
    {
        "id": "email",
        "prompt": "Write a short, polite email to a neighbour asking them to water your "
        "plants while you are away for one week.",
        "expect": [],
    },
]


def chat_request(model: str, prompt: str) -> dict[str, Any]:
    # think off and greedy decoding, so the base and fine-tuned answers differ only by the weights
    return {
        "model": model,
        "stream": False,
        "think": False,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 768},
    }


def ask(model: str, prompt: str, url: str) -> str:
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api/chat",
        data=json.dumps(chat_request(model, prompt)).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        reply: dict[str, Any] = json.load(response)
    return str(reply.get("message", {}).get("content", "")).strip()


def passed(answer: str, expect: Sequence[str]) -> bool | None:
    """True when every expected text is in the answer (case-blind); None when there is none."""
    if not expect:
        return None
    low = answer.lower()
    return all(e.lower() in low for e in expect)


def file_name(model: str) -> str:
    return model.replace(":", "-").replace("/", "-") + ".json"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", "<br>") or "(empty)"


def render(runs: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> str:
    models = list(runs)
    mark = {True: "pass", False: "FAIL", None: "read"}
    lines = ["| Prompt | Check | " + " | ".join(models) + " |", "|---" * (len(models) + 2) + "|"]
    for p in PROMPTS:
        answers = [str(runs[m].get(p["id"], {}).get("answer", "")) for m in models]
        checks = ", ".join(
            f"{m}: {mark[passed(a, p['expect'])]}" for m, a in zip(models, answers, strict=True)
        )
        lines.append(
            f"| **{p['id']}**<br>{_cell(p['prompt'])} | {checks} | "
            + " | ".join(_cell(a) for a in answers)
            + " |"
        )
    totals = []
    for m in models:
        results = [
            passed(str(runs[m].get(p["id"], {}).get("answer", "")), p["expect"]) for p in PROMPTS
        ]
        checked = [r for r in results if r is not None]
        totals.append(f"{m}: {sum(checked)}/{len(checked)}")
    return "Text checks passed: " + "; ".join(totals) + "\n\n" + "\n".join(lines) + "\n"


def run(model: str, url: str) -> None:
    answers: dict[str, dict[str, Any]] = {}
    for p in PROMPTS:
        start = time.monotonic()
        answer = ask(model, p["prompt"], url)
        answers[p["id"]] = {"answer": answer, "seconds": round(time.monotonic() - start, 1)}
        print(f"  {model} {p['id']:<14} {answers[p['id']]['seconds']:>6} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / file_name(model)).write_text(
        json.dumps(
            {"model": model, "request": chat_request(model, "")["options"], "answers": answers},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="General-ability regression check.")
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("models", nargs="+")
    args = parser.parse_args(argv)
    if args.command == "run":
        url = os.environ.get("CITETUNE_OLLAMA_URL", "http://127.0.0.1:11434")
        if not url.startswith(("http://", "https://")):
            raise SystemExit("CITETUNE_OLLAMA_URL must start with http:// or https://")
        for model in args.models:
            run(model, url)
        return 0
    runs = {
        m: json.loads((OUT / file_name(m)).read_text(encoding="utf-8"))["answers"]
        for m in args.models
    }
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print(render(runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
