"""Phase 0 GPU smoke test: tiny adapter -> 16-bit merge -> GGUF Q4_K_M -> Ollama -> one tool call.

  python -m citetune.smoke              all steps
  python -m citetune.smoke --check-only only ask the Ollama model for a tool call

Outputs go to data/smoke/ (git-ignored). Proves the pipeline, not that the model learned anything.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any

from citetune import DATA, ROOT

BASE_MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # Apache-2.0 on the model card, 2026-12-10
OLLAMA_NAME = "citetune-smoke:1.7b"
OUT = DATA / "smoke"
CHECK_TOOL = {
    "type": "function",
    "function": {
        "name": "find_vendor",
        "description": "Find a vendor on file by name.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
}
CHECK_PROMPT = "Find the vendor Thistledown Drains (synthetic)."


def check_request(model: str) -> dict[str, Any]:
    return {
        "model": model,
        "stream": False,
        "think": False,
        "messages": [{"role": "user", "content": CHECK_PROMPT}],
        "tools": [CHECK_TOOL],
    }


def tool_call_from(reply: Mapping[str, Any]) -> dict[str, Any]:
    """The first parsed tool call in an Ollama /api/chat reply, or an error naming what is wrong."""
    calls = reply.get("message", {}).get("tool_calls") or []
    if not calls:
        raise ValueError("The reply has no parsed tool call.")
    function: dict[str, Any] = calls[0]["function"]
    if function.get("name") != "find_vendor" or not isinstance(function.get("arguments"), dict):
        raise ValueError(f"Unexpected tool call: {function!r}")
    return function


def ask_ollama(model: str, url: str) -> dict[str, Any]:
    if not url.startswith(("http://", "https://")):
        raise ValueError("CITETUNE_OLLAMA_URL must start with http:// or https://")
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api/chat",
        data=json.dumps(check_request(model)).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        reply: dict[str, Any] = json.load(response)
    return reply


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 0 GPU smoke test.")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args(argv)
    url = os.environ.get("CITETUNE_OLLAMA_URL", "http://127.0.0.1:11434")

    if not args.check_only:
        from citetune.export.gguf import export, merge
        from citetune.train.sft import TrainSettings, train

        adapter = train(
            TrainSettings(
                base_model=BASE_MODEL,
                revision=REVISION,
                data=ROOT / "configs" / "smoke.jsonl",
                out_dir=OUT,
                max_steps=args.steps,
            )
        )
        merged = merge(BASE_MODEL, REVISION, adapter, OUT / "merged")
        print(f"GGUF: {export(merged, OUT, OLLAMA_NAME)}")

    function = tool_call_from(ask_ollama(OLLAMA_NAME, url))
    print(f"Tool call: {function['name']}({json.dumps(function['arguments'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
