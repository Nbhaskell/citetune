# Implementation Plan: CiteTune

Version 0.1 (draft for review). Build in phases. Each phase ends with an acceptance check; stop there and review before starting the next. Behavior comes from `TRD.md`. Local-first on Windows 11 (PowerShell) with one RTX 3080 (10 GB).

Ground rules for every phase: tests first for plain code; tests need no GPU, model, network or CiteFlow checkout; small commits; decisions recorded in `docs/DECISIONS.md`; synthetic data only; no hosted-model output in training data; no GPU training while CiteFlow's local `qwen3:8b` checks run.

## Phase 0: Repository, tooling and GPU smoke test

Tasks
1. Create the repo `citetune` with the structure in `TRD.md` section 3, MIT license, `.gitignore`, `.gitattributes`, `.env.example`, README and decisions log.
2. Python 3.13 environment with pinned dependencies: PyTorch (CUDA), transformers, PEFT, TRL, accelerate, datasets, bitsandbytes; `pytest`, `ruff`, `mypy`. License check of every installed package.
3. `tools/check_env.py`: reports Python, the NVIDIA driver and GPU memory, CUDA in PyTorch, Ollama and the llama.cpp tools, with Windows install hints. It must not fail the test suite.
4. `tools/llama_cpp.py`: fetches a pinned llama.cpp release (converter source and Windows quantize binary) into `.tools/` with SHA-256 checks.
5. Commit guards for personal information and secrets; CI with lint and tests only.
6. Model license check for Qwen3-1.7B, 4B and 8B on the model cards.
7. GPU smoke test on Qwen3-1.7B: a tiny LoRA adapter on a handful of hand-written tool-call examples, merged into the 16-bit base, converted to GGUF, quantized to Q4_K_M, loaded in Ollama with a Modelfile.
8. Fill in the Commands section of `CLAUDE.md`.

Acceptance: `pytest`, `ruff` and `mypy` pass; `check_env` prints a readable report; a tiny adapter on Qwen3-1.7B trains, merges into the 16-bit base, exports to GGUF (Q4_K_M), loads in Ollama with a Modelfile, and answers one tool call.

## Phase 1: Oracle agent and training data

Tasks
1. CiteFlow checkout at tag `v0.9-deploy-ready`; check of the tag and a clean tree before every use.
2. CiteTune facts file: new invented vendors and invoice layouts; scenario generation with new seeds through CiteFlow's universe builder, in CiteFlow's golden-file format.
3. Oracle agent over CiteFlow's MCP tool server; templated reasons per tool and family.
4. Scorer gate: only fully correct trajectories are written.
5. Export to the Qwen3 chat format with tool calls; the thinking-block choice (`TRD.md` question 2).
6. Overlap check against the dev set; counts by family; one family under-sampled on purpose.

Acceptance: every trajectory passes the CiteFlow scorer; generation is deterministic from a seed; counts by family are printed; the overlap check finds no shared scenario, seed or content hash with the golden dev or held-out sets; a sample has been read by eye.

## Phase 2: Baselines on the dev set

Tasks
1. Base Qwen3-1.7B and 4B as GGUF Q4_K_M in Ollama through the same export path as the fine-tuned models (no adapter).
2. CiteFlow runner and scorer on the dev set, 3 passes each, with prompt `agent-v1`.
3. Dev report with the CiteFlow Phase 8 numbers quoted beside them.

Acceptance: numbers in a report, with spread over 3 passes, per model and per family.

## Phase 3: Training runs and ablations

Tasks
1. LoRA or QLoRA on 1.7B, then 4B; settings in `configs/`; run records in `reports/runs/`.
2. Fit check for 4B in 10 GB (`TRD.md` question 1); trimming rule if needed.
3. Dev results for each run (after Phase 4's export path is used for each).
4. Ablations: training-set size 25%, 50%, 100%; with and without reason text.
5. Stretch: Qwen3-8B QLoRA.

Acceptance: loss curves; dev results per run; settings, data hash and library versions recorded for every run.

## Phase 4: Export and serving

Tasks
1. Merge, convert and quantize as in `TRD.md` section 7, as one command.
2. Modelfile with the Qwen3 template and tool-call format, checked against the current Ollama docs.
3. Template check on real CiteFlow runs before any scoring.

Acceptance: the fine-tuned model runs the full CiteFlow loop on 5 dev scenarios with parsed tool calls.

Note: Phase 3's dev results need this export path. Build the one-command export at the start of Phase 3 if the Phase 0 smoke scripts are not enough; Phase 4 then hardens it and runs the acceptance.

## Phase 5: Fresh sealed set and final runs

Tasks
1. Freeze the training: chosen runs, settings and data hashes recorded.
2. A separate session makes the sealed set (about 100 scenarios, all 9 families, new seed, new invented business) and records only its hash and counts here.
   Done 2026-12-12: 100 scenarios in git-ignored `data/sealed/`, made with `python -m citetune.data.sealed`; hash, counts and checks in D-034.
3. Sealed-set runner that reuses CiteFlow's `run_one`, `record` and scorer; checked against the CLI on one dev scenario.
4. One run per model; report with Wilson 95% intervals, per-family results, prompt-injection counts, time and tokens; error analysis.
5. General-ability regression check.

Acceptance: sealed report with intervals and error analysis; each model ran the sealed set exactly once.

## Phase 6: Case study and publishing prep

Tasks
1. README case study: the question, method, results, limits, and what did not work.
2. Model card for the adapter (a document in `reports/`; the weights are not published, D-003).
3. Reproduction steps for the dev numbers.
4. Pre-publish checklist.

Acceptance: a reader can reproduce the dev numbers from the README; the pre-publish checklist passes.

## After v1

- DPO or GRPO on top of the SFT adapter.
- Re-run on a future CiteFlow version.
