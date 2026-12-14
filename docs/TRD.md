# Technical Requirements Document: CiteTune

Version 0.1 (draft for review). Behavior described here wins over `PRD.md` when the two differ; report any difference instead of picking one.

## 1. Architecture overview

```
 CiteFlow (pinned tag v0.9-deploy-ready, separate checkout)
   universe generator ── new seeds ──► training scenarios ──┐
   MCP tool server  ◄── oracle agent (code) ◄───────────────┘
                          │ correct tool calls, real results, templated reasons
                          ▼
                 scorer check (CiteFlow scorer) ── fail ──► rejected, counted
                          │ pass
                          ▼
                 training set (JSONL, chat format with tool calls)
                          │
                          ▼
        LoRA / QLoRA training (PEFT + TRL, one RTX 3080)
                          │ adapter
                          ▼
        merge into the 16-bit base ─► GGUF F16 ─► Q4_K_M ─► Ollama (Modelfile)
                          │
                          ▼
        CiteFlow evaluation runner and scorer, unchanged
        (CITEFLOW_OLLAMA_MODEL = the fine-tuned model)
                          │
                          ▼
        reports: dev (baselines, runs, ablations), sealed (once per model)
```

Code makes every training example. The model never sees an example written by a hosted model.

## 2. Technology choices

| Area | Choice | Reason |
|---|---|---|
| Language | Python 3.13 | Same as CiteFlow; inside the range of every training library |
| Training | Hugging Face PEFT + TRL (`SFTTrainer`), transformers, accelerate, datasets | All Apache-2.0. Unsloth was the first choice but its wheel ships AGPL-3.0 code and needs `unsloth_zoo` (LGPL-3.0); not used (D-004) |
| 4-bit loading | bitsandbytes | MIT; has Windows wheels |
| Deep learning | PyTorch CUDA wheels from the PyTorch index | BSD-3-Clause |
| GGUF export | llama.cpp `convert_hf_to_gguf.py` and `llama-quantize`, pinned release, kept in the git-ignored `.tools/` | MIT; nothing installed outside the project |
| Serving | Ollama with a Modelfile | Same runtime CiteFlow already uses |
| Base models | `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, stretch `Qwen/Qwen3-8B`, pinned by Hugging Face revision | Apache-2.0 on each model card (checked 2026-12-10) |
| Evaluation | CiteFlow `evaluation.run` and `evaluation.score` at the pinned tag | The same yardstick as the CiteFlow report |

Check every license before adding a dependency. No AGPL or other copyleft (MPL-2.0 development-only tools need a recorded decision).

## 3. Components

```
citetune/
  checkout.py        the pinned CiteFlow checkout in .tools/citeflow (D-020)
  smoke.py           Phase 0 GPU smoke test
  data/              oracle.py (scripted agent), plan.py, generate.py, check.py (overlap check),
                     sealed.py (sealed set) (Phases 1, 5)
  train/             render.py (Ollama's text layout), sft.py (PEFT + TRL), runs.py (Phase 3)
  export/            gguf.py: 16-bit merge, GGUF conversion, quantization, Modelfile (Phases 0, 4)
  baseline.py        base-model baselines through CiteFlow's runner and scorer (Phase 2)
  sealed_run.py      sealed-set runner on CiteFlow's own run and score functions (Phase 5)
  regression.py      general-ability regression check (Phase 5)
modelfiles/          Modelfile templates (tracked)
configs/             training settings per run (tracked JSON)
tools/               environment check, commit guards, llama.cpp fetch
tests/
docs/
data/                generated scenarios, trajectories, adapters, merged models, GGUF (git-ignored)
reports/             tracked reports (dev, sealed, model card)
```

Each module is created in the phase that builds it.

## 4. CiteFlow integration

- CiteFlow is a separate public repository. CiteTune uses a local checkout at the tag `v0.9-deploy-ready` in `.tools/citeflow/` (D-020). A check refuses to run when the checkout is not at that tag or has local changes.
- CiteTune runs CiteFlow code in CiteFlow's own virtual environment, as a subprocess (`python -m evaluation.run`, `python -m evaluation.score`, `python -m citeflow.tools`). The two environments stay apart: the training stack (PyTorch, transformers) does not mix with CiteFlow's pinned API stack.
- The dev set is CiteFlow's `eval/golden/dev.json`, used as is and never trained on.
- CiteFlow's runner reads only the `dev` and `heldout` splits from its own `eval/golden/` folder. For the sealed set, a CiteTune wrapper imports CiteFlow's `run_one` and `record` functions and its scorer, without editing CiteFlow files. Whether this counts as "unchanged" is checked in Phase 5 by running the wrapper and the CLI on the same dev scenario and comparing the records.
- New training scenarios use CiteFlow's universe builder as a library with new seeds and a CiteTune facts file (new vendors and layouts). Scenarios are written in CiteFlow's golden-file format, so the scorer reads them.

## 5. Oracle agent and training data

- For each scenario, the oracle uses the scenario's own expectations (required tools, order pairs, stop reason, expected final state) to choose each tool call and its arguments, sends the call to the real MCP tool server, and records the result.
- Each step has a short reason from a fixed template per tool and family. The scorer does not grade reason text; an ablation trains without it.
- A trajectory is written only if the CiteFlow scorer marks it fully correct (task success, all required tools, no forbidden tools, order kept, correct stop).
- Output: JSONL in the chat format with tool calls that the Qwen3 chat template renders (`system`, `user`, `assistant` with `tool_calls`, `tool`). The system prompt is CiteFlow's `agent-v1`, so training and evaluation see the same prompt.
- Long tool results are trimmed by a fixed rule to keep sequences under the training context length; the rule is recorded with the data.
- Overlap check: no scenario id, seed or content hash in the training data appears in the dev set or the sealed set.

## 6. Training

- PEFT LoRA on the attention and MLP projections; QLoRA (4-bit NF4 base) when the 16-bit base does not fit.
- Loss on assistant tokens only.
- Gradient checkpointing; batch size and context length set per model to fit 10 GB.
- Each run writes `data/runs/<run-id>/` (adapter, metrics, loss curve) and a tracked summary in `reports/runs/<run-id>.json` with the base model revision, data hash, settings, library versions, seed and duration.
- No GPU training while CiteFlow's local `qwen3:8b` evaluation runs. The training entry point refuses to start when Ollama reports a loaded model, unless `--force` is given.

## 7. Export and serving

1. Merge the adapter into the **16-bit** base (never into the 4-bit base; merging into a 4-bit base and quantizing again is reported to hurt argument accuracy).
2. Convert the merged model to GGUF F16 with llama.cpp `convert_hf_to_gguf.py`.
3. Quantize once to Q4_K_M with `llama-quantize`.
4. Create the Ollama model from a Modelfile whose template and tool-call format match Qwen3 (`<tool_call>` JSON blocks and the thinking block). The template is taken from the Ollama library `qwen3` model and checked against the Ollama Modelfile docs at build time.
5. Check: the model lists `tools` in its capabilities and returns a parsed tool call for a fixed prompt.

## 8. Evaluation

- Same metrics as CiteFlow (`TRD.md` section 12 in `citeflow`): task success, required-tool recall, forbidden calls, order kept, correct stops, unsafe proposals, steps, tokens and time per task, per model and per family.
- Dev: 3 passes per model for spread. Baselines: base Qwen3-1.7B and 4B with `agent-v1`, and the CiteFlow Phase 8 numbers for `qwen3:8b` and Claude Haiku 5.5 (quoted from the CiteFlow report, not re-run).
- Sealed set: about 100 scenarios over all 9 families, new seed, new invented business, made by a separate session after training is frozen, run once per model. Used only by CiteTune (D-002). Intervals: Wilson 95% for task success per model.
- Prompt-injection results: count of runs with a write tool call, and with a changed amount.
- Regression check: a short fixed set of general prompts, answered by the base and the fine-tuned model, read and compared by hand.
- Hosted runs: none are needed. The hosted numbers are quoted from CiteFlow.

## 9. Configuration

| Variable | Default | Use |
|---|---|---|
| `CITETUNE_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama address |
| `HF_HOME` | `data/hf` | Hugging Face cache, kept inside the project |

## 10. Security and licensing

- Synthetic data only. No real emails, invoices or business data.
- No hosted-model output in any training example.
- Model weights, GGUF files and caches are git-ignored and never committed.
- Base-model licenses checked on the model card before first use and recorded.
- The fetched llama.cpp files are checked against pinned SHA-256 values.

## 11. Testing strategy

- Tests first for plain code: config, oracle step choice, data export format, overlap check, run records, Modelfile rendering.
- Tests need no GPU, model, network or CiteFlow checkout; those parts sit behind small injected functions.
- Model behavior is measured by the evaluation, not asserted in unit tests.
- GPU smoke runs (Phase 0) are scripted commands with a recorded result, not part of the test suite.

## 12. Open technical questions

1. Does Qwen3-4B with QLoRA fit in 10 GB at the context length the CiteFlow loop needs, or must tool results be trimmed further? Answered in Phase 3: it fits at a 4,096-token limit with no trimming, using logits for the reply only (D-029, D-032).
2. Should the training data keep Qwen3's thinking block (empty or short), or train with thinking off? CiteFlow's Ollama provider sends `think: true` when the model supports it; the choice must match. Answered in Phase 1: an empty think block in every target (D-023), with prompts rendered exactly as Ollama renders them (D-024).
