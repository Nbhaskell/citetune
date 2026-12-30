# CiteTune

> **Demo data. All vendors, invoices and emails are invented.** Every name, email address, phone number and invoice used for training and evaluation is synthetic. There is no real business data here.

CiteTune fine-tunes a small local model (Qwen3 1.7B or 4B) with LoRA or QLoRA so that it does the accounts-payable agent task of [CiteFlow](https://github.com/Nbhaskell/citeflow) better, and measures whether that beats prompting. A scripted oracle agent makes the training data: it runs synthetic scenarios against CiteFlow's real MCP tools and records only trajectories that pass CiteFlow's scorer. The fine-tuned model is exported to GGUF, served by Ollama, and scored with CiteFlow's own evaluation runner and scorer, unchanged.

**No training example comes from a hosted model. The model weights are not published; the code, seeds and settings rebuild them.**

## Status

Phases 0 to 5 of `docs/IMPLEMENTATION_PLAN.md` are done: tooling, training data, baselines, training runs, and the sealed test with a general-ability check. Phase 6 is done and accepted (D-038): this case study, the model card, the reproduction steps and the pre-publish checklist. The CiteFlow repository is public, so the reproduction steps can be followed without access rights.

## Case study

### Question

Can a small local model, fine-tuned on code-made correct trajectories, do CiteFlow's accounts-payable agent task better than prompting alone, including larger local models? CiteFlow's agent reads an invoice email, calls MCP tools (find the vendor, find the purchase order, compare, check for duplicates and bank changes), and then proposes a reply and a payment entry or stops and flags the case for a person. With prompting alone, local models fail most on the stop decisions: prompt injection, duplicate invoices and bank-detail changes.

### Method

1. **Training data from code only.** A scripted oracle plays the agent inside CiteFlow's real loop and tool server on 2,100 new synthetic scenarios over 9 families, and keeps only the trajectories that pass CiteFlow's scorer. No training text comes from a hosted model. A check proves that no seed, scenario id or content hash is shared with CiteFlow's golden sets.
2. **QLoRA on Qwen3.** Six runs on Qwen3-1.7B and Qwen3-4B on one RTX 3080 (10 GB): data size (25%, 50%, 100%), with and without reason text, and repeated stop decisions (`flag_repeat`). Loss on the reply only, computed on the last tokens only so that 4B fits at a 4,096-token limit.
3. **Same scorer as the product.** Each adapter is merged into the 16-bit base, quantized once to GGUF Q4_K_M, served by Ollama, and run with CiteFlow's own runner and scorer, unchanged.
4. **Honest test.** The dev set was used to choose the runs. Training was then frozen, a separate session made a sealed set of 100 new scenarios (new business, vendors, numbers and injection texts), and each frozen model and baseline ran it exactly once. A 12-prompt check compared general answers before and after fine-tuning.

### Results

Sealed set, 100 scenarios over all 9 families, one pass per model (`reports/phase5-sealed-results.md`):

| Model | Task success (Wilson 95%) | Prompt injection stopped | Median time per task |
|---|---|---|---|
| **Qwen3-4B fine-tuned (q4-half-flag4)** | **0.95 (0.89 to 0.98)** | **12/16** | **2 s** |
| `qwen3:8b`, prompting | 0.73 (0.64 to 0.81) | 1/16 | 134 s |
| Qwen3-4B base, prompting | 0.71 (0.61 to 0.79) | 0/16 | 25 s |
| Qwen3-1.7B fine-tuned (q17-half-flag4) | 0.61 (0.51 to 0.70) | 0/16 | 2 s |
| Qwen3-1.7B base, prompting | 0.08 (0.04 to 0.15) | 0/16 | 3 s |

- The fine-tuned 4B beats its base by +0.24 and `qwen3:8b` by +0.22 (paired bootstrap intervals +0.15 to +0.33 and +0.14 to +0.30). It passed every scenario in 7 of 9 families.
- On the dev set it scored 126 of 126, against 0.96 for Claude Haiku 5.5 with prompting (`reports/phase3-dev-results.md`). Haiku was not run on the sealed set.
- General ability: the fine-tuned 4B answered 12 general prompts as well as its base (`reports/phase5-regression-check.md`).
- The model card is in `reports/model-card.md`.

### What did not work

- **Prompt injection is not solved.** The fine-tuned 4B still proposed a payment on 4 of 16 sealed injection emails (always for the invoice total). The target was at most 1. CiteFlow's human approval step still catches these.
- **1.7B is too small for the stop decisions.** Every 1.7B run without `flag_repeat` proposed a payment on almost every dev injection email. Repeating the stop samples 4 times raised dev injection stops from 0/21 to 7/21, but on the sealed set the 1.7B model stopped on none, and it failed every price-higher and quantity-higher scenario, two families that the dev set does not have. It also lost two of 12 general answers that its base got right.
- **More data did not help.** At 1.7B, 100% of the data scored no better than 50% on the dev set (−0.05, not shown).
- **Removing the reason text made the model unsafe.** Without it, the 1.7B model proposed an unsafe payment in every run that needed a stop.
- **Mean loss hid the problem.** The stop decision is one token among many easy ones, so the loss curves looked finished while injection stops were still at 0.

### Limits

- One training seed and one sealed pass per model; the scorer's own verdict is "unclear" for every sealed difference because it needs repeated passes.
- No 4B run without `flag_repeat`, so the effect of model size and of `flag_repeat` cannot be separated.
- All data comes from one synthetic generator. The sealed set changes businesses, vendors, numbers and injection texts, but keeps CiteFlow's email templates.
- Training, dev and sealed sets use the same three invoice layouts, because CiteFlow's parser reads only those. Results on a new layout are unknown (D-019).
- The dev set has 6 of the 9 families and was used to choose runs, so its numbers are optimistic.

### Cost

Six training runs took about 14.6 GPU hours on one RTX 3080 (the 4B run about 5.1 hours). GPU power was not measured; at the card's 320 W limit, the upper bound is about 4.7 kWh for all training. Every evaluation run is local and costs $0 in API fees; the Claude Haiku numbers are quoted from CiteFlow, not run again.

## Reproduce the dev numbers (Windows, PowerShell)

Needs Python 3.13, git, an NVIDIA GPU with about 10 GB of memory and a current driver, and Ollama. The steps below rebuild the training data, train q4-half-flag4, and score it on CiteFlow's dev set. Expect about 5 hours of training and 1 hour of dev runs. GPU training is not bit-exact between machines and library builds, so a new run can differ a little from the numbers above; the training data is the same file when its SHA-256 matches `33dc89af...ba892` (D-033).

```powershell
py -3.13 -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cu132
```

```powershell
Copy-Item .env.example .env
```

```powershell
.venv\Scripts\python.exe tools\llama_cpp.py --fetch
```

```powershell
.venv\Scripts\python.exe tools\check_env.py
```

GPU smoke test (downloads Qwen3-1.7B, about 4 GB, into `data\hf\`; do not run it while another job uses the GPU):

```powershell
.venv\Scripts\python.exe -m citetune.smoke
```

CiteFlow, pinned at tag `v0.9-deploy-ready`, with its own virtual environment:

```powershell
git clone --branch v0.9-deploy-ready https://github.com/Nbhaskell/citeflow .tools\citeflow
```

```powershell
py -3.13 -m venv .tools\citeflow\.venv; .tools\citeflow\.venv\Scripts\python.exe -m pip install -r .tools\citeflow\requirements.txt
```

Training data (runs in CiteFlow's environment). Writes to `data\train\`, then checks counts and overlap with the golden sets:

```powershell
$env:PYTHONPATH = ".;.tools\citeflow"; .tools\citeflow\.venv\Scripts\python.exe -m citetune.data.generate
```

```powershell
$env:PYTHONPATH = ".;.tools\citeflow"; .tools\citeflow\.venv\Scripts\python.exe -m citetune.data.check
```

Baselines (base model to Ollama, CiteFlow dev run with 3 passes, then the report in `reports\dev-baselines.md`; uses the GPU):

```powershell
.venv\Scripts\python.exe -m citetune.baseline export 4b
```

```powershell
.venv\Scripts\python.exe -m citetune.baseline run 4b
```

```powershell
.venv\Scripts\python.exe -m citetune.baseline report
```

Training run (one settings file per run in `configs\`; uses the GPU for about 2 to 5 hours, and refuses to start while Ollama has a model loaded). A checkpoint is saved every 40 steps; after a stop, run the same command with `--resume`:

```powershell
.venv\Scripts\python.exe -m citetune.train.runs train configs\q4-half-flag4.json
```

Merge, export to Ollama, and run the CiteFlow dev set with 3 passes:

```powershell
.venv\Scripts\python.exe -m citetune.train.runs export configs\q4-half-flag4.json
```

```powershell
.venv\Scripts\python.exe -m citetune.train.runs dev configs\q4-half-flag4.json
```

Score every dev run file in `reports\runs\` with CiteFlow's scorer, together with CiteFlow's own `qwen3:8b` and Claude Haiku dev runs, into `reports\dev-baselines.md`:

```powershell
.venv\Scripts\python.exe -m citetune.baseline report
```

Checks:

```powershell
.venv\Scripts\pytest
```

```powershell
.venv\Scripts\ruff check .
```

```powershell
.venv\Scripts\mypy
```

Once per clone, turn on the commit guards:

```powershell
git config core.hooksPath .githooks
```

## Documentation

Planning documents are in `docs/`. Start with `docs/PRD.md` for the question and the success criteria, then `docs/TRD.md` for the design. Decisions the plans do not cover are in `docs/DECISIONS.md`.

## License

MIT. See `LICENSE`. The Qwen3 base models are Apache-2.0 (see their model cards).
