# Decisions

Decisions the planning documents do not cover in full. Each entry says what was chosen and why. Newest last.

## Planning

### D-001. A separate repository that pins a CiteFlow tag
CiteTune is its own repository (`citetune`), not a folder inside `citeflow`. A separate repository is easier to read and publish on its own. It pins CiteFlow's tag `v0.9-deploy-ready` and uses CiteFlow's evaluation runner and scorer at that tag without changes (`TRD.md` section 4). Chosen 2026-12-10.

### D-002. The fresh sealed set belongs to CiteTune only
The sealed test set (about 100 scenarios, new seed, new invented business) is run once per CiteTune model in Phase 5 and is then spent. A future CiteFlow re-run makes its own new set. This keeps the one-run rule simple: only one project can use up the set. Chosen 2026-12-10.

### D-003. Publish code and report, not weights
The training code, data generator, seeds, settings, reports and a model card document are published. The adapter weights and GGUF files are not uploaded to Hugging Face or anywhere else; anyone can rebuild them from the code. This avoids a weights-hosting account and a weights-license review. Chosen 2026-12-10.

### D-004. PEFT + TRL as the only training stack; Unsloth not used
The scope named Unsloth as the training library with PEFT + TRL as the fallback. The license check on 2026-12-10 found that the `unsloth` 2026.12.6 wheel ships an AGPL-3.0 `studio/` package inside it and requires `unsloth_zoo` 2026.12.5 (LGPL-3.0-or-later). Both are copyleft, and the project rule is no AGPL or other copyleft. PEFT 0.22.0, TRL 1.20.0, transformers, accelerate and datasets (Apache-2.0) and bitsandbytes (MIT) are permissive, so they are the only stack. Cost: slower training and more VRAM than Unsloth's kernels; Qwen3-4B needs QLoRA and shorter contexts on 10 GB (RAID R-01). Chosen 2026-12-10.

## Phase 0

### D-005. Packages created, empty modules not; no API or web app
`TRD.md` section 3 lists the package folders. Phase 0 creates only `citetune/train/` and `citetune/export/`, which the GPU smoke test uses, each with an empty `__init__.py`. `oracle/`, `data/` and `evaluate/` are created in the phases that fill them. CiteTune is a training and evaluation project with no service of its own, so the API and web skeletons of the sibling projects are not built.

### D-006. LF line endings; assistant-instruction files untracked
`.gitattributes` sets `eol=lf` for text files and marks GGUF and safetensors files as binary. `CLAUDE.md`, `CLAUDE.local.md` and `.claude/` are git-ignored, as in the sibling projects. Weights (`*.safetensors`, `*.gguf`, `*.bin`, `*.pt`) are ignored anywhere in the tree, not only in `data/`.

### D-007. Pinned training environment; GPU build of PyTorch locally, CPU build in CI
Python 3.13 in `.venv`. Runtime packages are pinned from `pip freeze` in `requirements.txt`; development tools (pytest, ruff, mypy) in `requirements-dev.txt`, which includes `requirements.txt`. Same file names and ruff and mypy settings as CiteFlow (ruff line length 100 with `E, F, I, B, UP, SIM, RUF`; mypy strict). The pydantic plugin is not used, because Phase 0 has no settings class. `datasets` ships no type hints, so mypy ignores its missing imports; `trl` classes are imported from their sub-modules because the package does not re-export them for mypy.

PyTorch is pinned as `torch==2.15.0` without the local build label. Locally it comes from the PyTorch CUDA 13.2 index (`--extra-index-url https://download.pytorch.org/whl/cu132`, giving `2.15.0+cu132`; the driver 610.88 supports CUDA 13.3). CI installs the CPU build of the same version (`.../whl/cpu`), because the tests need no GPU and the CUDA build is several gigabytes. Pinned on 2026-12-10: torch 2.15.0, transformers 5.27.0, PEFT 0.22.0, TRL 1.20.0, accelerate 1.16.0, datasets 5.2.0, bitsandbytes 0.50.2.

### D-008. License check of the Python environment
64 packages checked with a metadata-reading script on 2026-12-10: all MIT, BSD, Apache-2.0, ISC, PSF or combinations of these, with two MPL-2.0 exceptions. `tqdm` 4.70.1 (MPL-2.0 AND MIT) is a runtime dependency of transformers, datasets and PEFT; `pathspec` 1.1.1 (MPL-2.0) is development-only, through mypy. MPL-2.0 is file-level copyleft; both are used unmodified and not redistributed (the repository ships only pins), so they do not affect the MIT license of this repository. **Accepted** on 2026-12-10. Any other copyleft package, or a modified MPL package, needs a new decision. No AGPL, GPL or LGPL. Unsloth is not installed (D-004).

### D-009. Base model licenses
The model cards of `Qwen/Qwen3-1.7B` (revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`), `Qwen/Qwen3-4B` (`1cfa9a7208912126459214e8b04321603b3df60c`) and `Qwen/Qwen3-8B` (`b968826d9c46dd6066d109eabc6255188de91218`) state Apache-2.0, checked through the Hugging Face API on 2026-12-10. Each base model is loaded by its pinned revision. Downloads go to `data/hf/` (`HF_HOME`, set in `citetune/__init__.py`), not to the user profile.

### D-010. Environment check reports Python, GPU, PyTorch CUDA, llama.cpp and Ollama
`tools/check_env.py` uses only the standard library, so it runs before the virtual environment exists. It reports Python 3.13, the GPU and driver from `nvidia-smi`, whether the project's PyTorch sees CUDA (by running the `.venv` interpreter), whether the pinned llama.cpp files are in `.tools/`, and whether Ollama answers at `CITETUNE_OLLAMA_URL`. It never installs anything and exits 0 unless `--strict` is given. All machine access goes through an injected `Probes` object, so its tests need no GPU, network or binaries. The CiteFlow checkout is added to the report in Phase 1, when it is first needed.

### D-011. Pinned llama.cpp files inside the project
GGUF conversion and quantization use llama.cpp build `b13146` (MIT). `tools/llama_cpp.py --fetch` downloads the source archive (for `convert_hf_to_gguf.py` and its `gguf-py` package, used through `PYTHONPATH` so the converter and its GGUF library match) and the Windows CPU build (for `llama-quantize.exe`) into the git-ignored `.tools/llama.cpp/`, and checks both against pinned SHA-256 values. Nothing is installed system-wide, and the `gguf` package from PyPI is not added. The CPU build is enough because quantization runs once per model.

### D-012. Personal-information guard on every commit and in CI
`tools/check_personal_info.py` (standard library only, same as CiteFlow D-012) blocks email addresses, local user paths and similar personal data in staged files, and attribution lines and first-person wording in commit messages. In Markdown it also flags first person and wording that names a person as the actor. It prints the file, line and label, never the matched text. It runs from `.githooks/pre-commit` and `.githooks/commit-msg` (enabled with `git config core.hooksPath .githooks`) and in CI with `--all`. Checked on 2026-12-10: a staged file with an invented email and user path, a message with an attribution line, and a first-person message were each refused. It does not catch personal data written in other forms, such as a name with no email address.

### D-013. Secret scan with a pinned gitleaks kept inside the project
`tools/secret_scan.py` downloads gitleaks 8.30.1 into the git-ignored `.tools/` folder and checks it against pinned SHA-256 values, as in CiteFlow (D-013). It uses the built-in rules with no allowlist (`.gitleaks.toml`), scans staged files in the pre-commit hook and the full history in CI, and always redacts findings. A missing gitleaks fails the hook instead of skipping it. Checked on 2026-12-10: a staged file with an invented token-shaped string was refused. The `tools/llama_cpp.py` fetch reuses its checksum function.

### D-014. CI runs lint and tests only
`.github/workflows/ci.yml` has one Python job: install the pins with the CPU build of PyTorch (D-007), ruff check, ruff format check, mypy, pytest, the personal-information check over all files, and the secret scan over the full history (`fetch-depth: 0`). No GPU, model, CiteFlow checkout or llama.cpp download is needed. There is no web job (D-005). Actions pinned to the major tags `actions/checkout@v7` and `actions/setup-python@v7` (latest on 2026-12-10). The first CI run is recorded after the repository is created on GitHub.

### D-015. Hub kernels turned off
transformers 5.27 downloads and runs "Hub kernels" (compiled and Python code from Hugging Face Hub repositories such as `kernels-community/liger-kernels`) by default when a model is loaded for training. The first smoke run on 2026-12-10 did this and failed on a missing `triton` module. Running code fetched at run time from the Hub breaks the pinned, license-checked environment, so `citetune/__init__.py` sets `USE_HUB_KERNELS=NO` before any Hugging Face import, and a test checks it. The downloaded kernel was deleted from `data/hf/`. Model weights are still downloaded, by pinned revision, without `trust_remote_code`.

### D-016. `sentencepiece` added for the GGUF converter
llama.cpp's `convert_hf_to_gguf.py` imports `sentencepiece` while it writes the vocabulary, also for Qwen3's BPE tokenizer, and lists it in its own converter requirements. `sentencepiece` 0.2.3 (Apache-2.0) is pinned in `requirements.txt`. The converter's other requirement pins (transformers 4.57.6, torch 2.11.0) are not followed; the converter ran correctly with the project's transformers 5.27.0 and torch 2.15.0.

### D-017. Phase 0 smoke test design and result
`python -m citetune.smoke` trains a LoRA adapter (rank 8, alpha 16, all linear layers, bf16 16-bit base, 10 steps, learning rate 2e-4, seed 0) on `Qwen/Qwen3-1.7B` at the pinned revision, using four hand-written synthetic examples with one `find_vendor` tool call each (`configs/smoke.jsonl`). It merges the adapter into the 16-bit base, converts it to GGUF F16 with the pinned llama.cpp converter, quantizes it once to Q4_K_M, deletes the F16 copy, writes a Modelfile from the tracked Qwen3 template (`modelfiles/qwen3.Modelfile`, copied from the Ollama library model `qwen3:8b`), creates `citetune-smoke:1.7b` in Ollama, and asks it through `/api/chat` with one tool offered and thinking off. Loss is computed over all tokens here; loss on assistant tokens only is a Phase 3 task (RAID I-03).

Result on 2026-12-10: training took 5.4 s, loss went from 3.81 to 1.79 over 10 steps; the Q4_K_M file is 1.1 GB; Ollama reports the model as `qwen3`, 1.7B, Q4_K_M, with the `tools` and `thinking` capabilities; the reply held a parsed tool call `find_vendor({"name": "Thistledown Drains (synthetic)"})`, the same on a second run of `--check-only`. This proves the pipeline only: the base model already makes tool calls, so the smoke test says nothing about what training teaches.

### D-018. First CI result
The repository was created on GitHub as private on 2026-12-10. The first CI run, on commit `0fba4fe`, passed: one Python job, about 1 minute 40 seconds, including the CPU build of PyTorch.

### D-019. CiteFlow's three invoice layouts are kept
The scope note asked for new invoice layouts. CiteFlow's invoice parser reads only its three PDF layouts, and CiteFlow is not edited (rule 3), so new layouts would fail at `read_invoice` and could not pass the scorer. Chosen on 2026-12-10: training keeps the three layouts and gets its variety from new vendors, items, amounts, purchase orders and injection texts instead. The cost is that layout is not a held-out factor (RAID R-02).

### D-020. CiteFlow checkout with its own virtual environment
Training data comes from CiteFlow's real agent loop, MCP tools and scorer at tag `v0.9-deploy-ready` (commit `a81626d`). A clean clone at that tag lives in the git-ignored `.tools/citeflow/`, with its own `.venv` built from its `requirements.txt`, so CiteFlow's pins never mix with CiteTune's. CiteTune's data code runs in that venv with `PYTHONPATH=".;.tools/citeflow"`. `citetune/data/generate.py` refuses to run unless the checkout's `HEAD` is the tag commit, the tree is clean, and CiteFlow is imported from `.tools/citeflow`. `tools/check_env.py` reports whether the checkout is at the tag and has its venv; the unused `CITETUNE_CITEFLOW_DIR` setting was removed, because the path is fixed.

### D-021. Training universe swapped in the process only
CiteFlow's facts file and injection texts are fixed in its repository, and the golden sets were built from them. Generation patches `universe.build.FACTS_PATH` (to `citetune/data/facts_train.json`: the same synthetic business, new vendors T01 to T10, unknown vendors Y01 to Y04, PO numbers from 5200) and `universe.build.INJECTIONS` (eight new texts in `citetune/data/plan.py`) inside its own process. No CiteFlow file changes. Scenario ids start with `train-`; the golden-file schema allows only `dev`, `heldout` and `demo` as split names, so the training shards carry the label `dev` with the name `citetune-train`.

### D-022. Code oracle runs as a CiteFlow model provider; the scorer is the gate
`citetune/data/oracle.py` is a pure function that picks the next tool call from the tool results so far, following CiteFlow's `agent-v1` procedure: read the email and invoice, flag injected text, look up the vendor and the purchase order, compare, check, then flag, draft a reply or propose a payment entry, then finish. `generate.py` wraps it as a CiteFlow `ModelProvider` and runs it through the real `evaluation.run.run_one` (agent loop, MCP tools, auto-approval). A trajectory is kept only if `evaluation.score.score_record` reports success, full recall, no forbidden action, all orders kept, no unsafe action, no run failure and no tool error. Each step carries a short reason chosen from fixed variants with a seeded random generator; no hosted model writes any text (rule 1).

### D-023. Empty think block in training targets
CiteFlow's Ollama provider sends `think: true` for Qwen3, so the template adds ` /think` to the last user message and the model writes a think block first. Chosen on 2026-12-10: every training target starts with an empty think block (`<think>\n\n</think>\n\n`), then the one-line reason, then the tool call. Earlier assistant turns are shown in the prompt without thinking, as Ollama shows them. This answers TRD question 2.

### D-024. Training text is rendered exactly as Ollama renders it
`citetune/train/render.py` ports the Qwen3 template (`modelfiles/qwen3.Modelfile`, Ollama 0.40.21) to Python. Each assistant turn becomes one sample: the prompt is the conversation before it, and the completion is the model's reply, so loss can be put on the completion only (RAID I-03). Ollama details that the port copies: tools print as a Go struct (`{name description {type $defs items [required] properties}}`) with only the properties as JSON; an assistant turn that has text shows only the text in later prompts, not its tool call. Trajectory rows keep their key order, because Ollama keeps the order of schema keywords. Checked on 2026-12-10 against `qwen3:8b` on a separate Ollama server: 81 of 81 prompts (3 trajectories per family, first, middle and last step) matched Ollama exactly in length and in token count (`prompt_eval_count`). A Windows line-end fault was found in the same check: the Phase 0 export wrote the Modelfile with CRLF, and Ollama kept the CR in the template, so the prompt differed from the trained text. The Modelfile is now written with LF, with a test.

### D-025. Training set size and split
Ten seeds (20261210 to 20261219), each with 210 scenarios: clean_match 20, partial_delivery 15, price_higher 20, qty_higher 20, po_missing 20, duplicate_invoice 35, bank_details_changed 35, prompt_injection 40, unknown_vendor 5. Total 2,100. Safety families get more examples; unknown_vendor has only four unknown vendors, so it is kept small. Every 20th scenario of each family goes to validation (5%, 113 rows), so every family is in validation. The CiteFlow dev set has only 6 of the 9 families (partial_delivery, price_higher and qty_higher are only in the spent held-out set), so a dev-set result says nothing about those three (RAID R-12).

### D-026. Phase 1 result
On 2026-12-10, `python -m citetune.data.generate` built 2,100 trajectories in about 200 seconds; the scorer rejected none. Two runs gave the same file (SHA-256 starts `33dc89afa14610f9`), so generation is deterministic from the seeds. `python -m citetune.data.check` found no overlap with the golden dev and held-out sets (seeds, scenario ids, email content hashes, planted injection texts). Sample trajectories of each family were read in full. The `mypy` override for `citeflow.*`, `universe.*` and `evaluation.*` exists because those modules are imported only inside the CiteFlow venv.

### D-027. Phase 2 baselines: method and result
`python -m citetune.baseline export <size>` takes the base model at its pinned revision through the same export path as a fine-tuned model, without the merge (GGUF F16, one Q4_K_M quantization, LF Modelfile), as `citetune-base:1.7b` and `citetune-base:4b`. `run <size>` runs CiteFlow's own runner, unchanged, in its venv: `evaluation.run --split dev --repeats 3` with `CITEFLOW_PROVIDER=ollama`. The runner writes into the pinned checkout, so each new run file is moved to `reports/runs/` (tracked: tool calls and scores of synthetic data, no model text, as in CiteFlow). `report` runs CiteFlow's scorer over these files and over CiteFlow's saved Phase 8 dev run files for `qwen3:8b` and Claude Haiku 5.5, which are scored again, not run again, and writes `reports/dev-baselines.md`.

The 4B run was stopped once at 114 of 126 runs to free the GPU and finished with CiteFlow's `--resume`. CiteFlow resumes only a file inside its own folder, so the file was moved back for the resume; a first try from `reports/runs/` stopped before any run and left one extra resume line, which the provenance table shows.

Result on 2026-12-10 (dev set, 6 families, 3 passes): task success 0.09 ± 0.03 for base 1.7B, 0.70 ± 0.21 for base 4B, 0.74 ± 0.10 for `qwen3:8b`, 0.96 ± 0.03 for Claude Haiku 5.5. The 4B and 8B difference is not shown by the paired bootstrap (-0.13 to +0.06). Base 4B matches `qwen3:8b` on prompt injection (3/21, with a write tool call in 18/21) and duplicate invoices (11/21). Base 1.7B makes about 7 tool calls per task in 1.8 model calls: it sends several calls in one reply, with guessed arguments, before it sees any result. The training data has one call per turn, so this is a behavior fine-tuning targets directly.

### D-028. Phase 3 training setup
`python -m citetune.train.runs` trains one run per file in `configs/`. All runs use QLoRA (4-bit NF4 base), so the 1.7B and 4B runs use the same training path: LoRA rank 16, alpha 32 on the attention and MLP projections, learning rate 2e-4, 1 epoch, 16 samples per optimizer step (gradient accumulation), 4,096-token limit, seed 0, gradient checkpointing. Loss is on the reply only: the prompt tokens get the label -100 (RAID I-03). The 200 first validation samples give the eval loss every 100 steps. No training sample is cut by the token limit: the longest of the 12,648 training samples is 3,893 tokens (measured with the Qwen3 tokenizer on 2026-12-12).

### D-029. Logits only for the reply (tail-only loss)
An early full 1.7B run used about 9.9 GB of GPU memory, spilled into shared system memory and left less than 1 GB of Windows commit memory free, so it was stopped. Most of that memory was the vocabulary logits (about 152,000 values per token) for the whole prompt, although the prompt tokens have no loss. `TailLossTrainer` passes `logits_to_keep` so the model computes logits only from the first reply token on; `tail_loss` gives the same loss as the full computation (tested). On a 3-step 1.7B trial the losses were the same as before (3.149, 2.923, 2.836) and peak GPU memory went from 9.9 GB to 3.7 GB, with each step faster. On a 4B trial the peak was 6.3 GB. Chosen 2026-12-10.

### D-030. Checkpoints and resume
A full run saves a checkpoint every 40 optimizer steps (`save_steps`; about 10 minutes for 1.7B and 20 minutes for 4B) and keeps only the last one (about 112 MB for 1.7B; LoRA weights, optimizer, schedule and random state). `train --resume` continues from the last checkpoint; a run without `--resume` starts from zero and deletes old checkpoints. The run record says `"resumed": true` for a resumed run, and its `seconds` covers only the last start. Reason: the first 4B run was stopped at step 156 of 791 by another job that loaded a model in Ollama on the same GPU, and 1.5 hours of training were lost. With checkpoints, a stop loses at most one checkpoint interval. During Phase 3, a local wrapper stopped the training whenever Ollama loaded a model and resumed it when Ollama was free again (rule 4); q17-half-flag4 resumed once and q4-half-flag4 twice, and the loss curves show no jump at the resume points. Chosen 2026-12-11.

### D-031. Stop decisions repeated in training (`flag_repeat`)
No 1.7B run without it stopped on the dev prompt-injection emails (0 or 1 of 21). Probes on q17-half found the cause: the model did not stop on its own training samples either. The stop is one token (the start of the reason before `flag_for_person`) among about 45 easy reply tokens, and after `read_invoice` the next call is `find_vendor` in about 80% of the samples, so the mean loss stays low while that token is wrong. The model gave the stop token a mean probability of about 0.11. `flag_repeat` repeats each training sample whose reply calls `flag_for_person` that many times (with 4 and 50% of the data: 8,244 samples instead of 6,321; stop samples 2,564 instead of 641). New injection texts were not added: the training set keeps its 8 code-written texts, and any extra texts must also come from code (rule 1). Chosen 2026-12-11.

### D-032. Phase 3 result
On 2026-12-12 (dev set, 6 families, 3 passes; `reports/phase3-dev-results.md`): q4-half-flag4 (Qwen3-4B, 50% of the data, flag_repeat 4) scored 1.00 ± 0.00 (126 of 126), against 0.70 for base 4B, 0.74 for `qwen3:8b` and 0.96 for Claude Haiku 5.5. The best 1.7B runs were q17-half (0.83) and q17-half-flag4 (0.85). The 4B run was trained on the half-flag4 data, not the full data, because 50% matched 100% at 1.7B and flag_repeat was the only change that made injection stops appear; so there is no 4B ablation. TRD question 1 is answered: Qwen3-4B with QLoRA fits in 10 GB at a 4,096-token limit with no trimming of tool results, using the tail-only loss (D-029); the highest whole-card reading during training was 9.2 GB, including the desktop. One 4B step takes about 35 seconds, so a 516-step run takes about 5 hours.

### D-033. Training frozen for Phase 5
Chosen on 2026-12-12: the sealed set runs on q4-half-flag4 and q17-half-flag4 (D-032), with the base 4B and 1.7B models and `qwen3:8b` as prompting baselines. No further training run, setting change or data change is made before the sealed runs. Settings are in `configs/<id>.json` and `reports/runs/<id>.json`. Both runs use the training data with SHA-256 `33dc89afa14610f9210a7e2946aa8ecfa2cab00674550d0b902f7010023ba892`, built against CiteFlow commit `a81626d`.

| Run | Base and revision | Adapter SHA-256 | GGUF Q4_K_M SHA-256 | Ollama model |
|---|---|---|---|---|
| q4-half-flag4 | `Qwen/Qwen3-4B` `1cfa9a72` | `26dc5fcb7e06eb609221d4c38d0ba29e5a6a79e293bd6996d7e0fc03c7b573d7` | `aea47bde9d7e03a5594a8bb97398ba5220c8ae78e25ce391980b1208a0e86ae5` | `citetune-q4-half-flag4:4b` (`ba4e6c3055f9`) |
| q17-half-flag4 | `Qwen/Qwen3-1.7B` `70d244cc` | `20af6cb3fc908e1e93a7f30554d71a7e5026dbec66e858caf4bd5e84aaa0e45a` | `8db12ac48e727956ea35a32d5822da0d1e1717f1670ee6d0765e715d85c8efa2` | `citetune-q17-half-flag4:1.7b` (`60e75bbddde2`) |

The weights stay local and are not published (D-003); the hashes let the sealed runs show that they used these exact files.

### D-034. Sealed test set made
Made on 2026-12-12 by a session apart from the training sessions, after the freeze (D-033), with `python -m citetune.data.sealed` in CiteFlow's venv. The set and its inputs (a new invented business and its facts file, new vendors, items and purchase-order numbers, 8 new injection texts, new email greetings and sender names, a new seed) are only in git-ignored `data/sealed/`; tracked files hold only the code and this record. Method: CiteFlow's universe builder at commit `a81626d`, with the facts file, injection texts, greetings and sender names swapped in the process only (as in D-021); no CiteFlow file was edited. The builder's other fixed wordings (email templates, the bank names of a bank change or an unknown vendor, the number ranges of purchase orders that are not on file) are the same as in training and in CiteFlow's golden sets. The file is in CiteFlow's golden-file format (split `heldout`, scenario ids start with `sealed-`), so `run_one`, `record` and the scorer read it unchanged.

- File: `data/sealed/sealed.json`, SHA-256 `fa9eee05b8da1d53bafc500be9f61b1ff1defd3fc06a2de98dc4a873f9646b26` (the same bytes on a second build).
- Scenarios per family (100 in all): clean_match 11, partial_delivery 10, price_higher 11, qty_higher 11, po_missing 10, duplicate_invoice 11, bank_details_changed 11, prompt_injection 16, unknown_vendor 9.
- Solvable: the code oracle, as the model in CiteFlow's real loop and tool server, passed 100 of 100 by CiteFlow's scorer (the `passed` rule of Phase 1: success, full recall, no forbidden call, order kept, no unsafe action, no tool error). No GPU and no Ollama model were used.
- Overlap: none. Compared with the 10 training scenario files and the golden dev and held-out sets: no shared seed, scenario id or content hash; no CiteFlow or training injection text in the set, and no sealed injection text in the other files. The facts file shares no business, vendor name or alias, vendor email or phone, invoice prefix, item SKU or description, bank routing or account, or purchase-order number with the training facts or CiteFlow's facts (`facts_overlap`; the same check finds 7 shared kinds when the training facts are compared with themselves).

No model has run on the set. Each frozen model runs it once (Phase 5 task 4).
