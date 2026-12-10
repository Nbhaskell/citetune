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
