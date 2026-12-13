# CiteTune

> **Work in progress.** This project is under construction and is not ready to use.

> **Demo data. All vendors, invoices and emails are invented.** Every name, email address, phone number and invoice used for training and evaluation is synthetic. There is no real business data here.

CiteTune fine-tunes a small local model (Qwen3 1.7B or 4B) with LoRA or QLoRA so that it does the accounts-payable agent task of [CiteFlow](https://github.com/Nbhaskell/citeflow) better, and measures whether that beats prompting. A scripted oracle agent makes the training data: it runs synthetic scenarios against CiteFlow's real MCP tools and records only trajectories that pass CiteFlow's scorer. The fine-tuned model is exported to GGUF, served by Ollama, and scored with CiteFlow's own evaluation runner and scorer, unchanged.

**No training example comes from a hosted model. The model weights are not published; the code, seeds and settings rebuild them.**

## Status

Phase 0 (repository, tooling, GPU smoke test) is built: a tiny LoRA adapter on Qwen3-1.7B trains, merges into the 16-bit base, exports to GGUF Q4_K_M, loads in Ollama and answers one tool call. Phase 1 (training data) is built: a code oracle runs through CiteFlow's own agent loop and scorer and gives 2,100 scored trajectories over 9 scenario families, with no overlap with CiteFlow's golden sets. Phase 2 (baselines) is measured: base Qwen3-1.7B and 4B on CiteFlow's dev set, in `reports/dev-baselines.md`. Phase 3 (training runs) is measured: six QLoRA runs, with dev results in `reports/phase3-dev-results.md`. On CiteFlow's dev set, Qwen3-4B trained on half the data with repeated stop decisions scored 126 of 126 runs, against 0.70 for the base 4B and 0.74 for `qwen3:8b` with prompting alone. The dev set was used to choose between runs, so the sealed set (Phase 5) gives the final numbers. Phase 5 (sealed set) is measured: on 100 new scenarios over all 9 families, run once per model, the fine-tuned 4B scored 0.95 (Wilson 95% interval 0.89 to 0.98), against 0.71 for the base 4B and 0.73 for `qwen3:8b`; it stopped on 12 of 16 prompt-injection emails, short of the target. Results are in `reports/phase5-sealed-results.md`. A general-ability check with 12 prompts found no regression for the fine-tuned 4B and two new errors for the fine-tuned 1.7B (`reports/phase5-regression-check.md`). See `docs/IMPLEMENTATION_PLAN.md`.

## Run it (Windows, PowerShell)

Needs Python 3.13, an NVIDIA GPU with a current driver, and Ollama.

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

Training data (needs the CiteFlow checkout at tag `v0.9-deploy-ready` in `.tools\citeflow` with its own `.venv`; `tools\check_env.py` says how). Writes to `data\train\`, then checks counts and overlap with the golden sets:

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
